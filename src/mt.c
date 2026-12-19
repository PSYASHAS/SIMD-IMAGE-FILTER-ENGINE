#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200112L
#endif

#include "mt.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <process.h>
#include <windows.h>

typedef HANDLE             mt_thread_t;
typedef CRITICAL_SECTION   mt_mutex_t;
typedef CONDITION_VARIABLE mt_cond_t;

static inline void mt_mutex_init(mt_mutex_t *m)    { InitializeCriticalSection(m); }
static inline void mt_mutex_destroy(mt_mutex_t *m) { DeleteCriticalSection(m); }
static inline void mt_mutex_lock(mt_mutex_t *m)    { EnterCriticalSection(m); }
static inline void mt_mutex_unlock(mt_mutex_t *m)  { LeaveCriticalSection(m); }
static inline void mt_cond_init(mt_cond_t *c)      { InitializeConditionVariable(c); }
static inline void mt_cond_destroy(mt_cond_t *c)   { (void)c; }
static inline void mt_cond_wait(mt_cond_t *c, mt_mutex_t *m) {
    SleepConditionVariableCS(c, m, INFINITE);
}
static inline void mt_cond_signal(mt_cond_t *c)    { WakeConditionVariable(c); }
static inline void mt_cond_broadcast(mt_cond_t *c) { WakeAllConditionVariable(c); }

int mt_default_threads(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int n = (int)si.dwNumberOfProcessors;
    if (n < 1) n = 1;
    if (n > MT_MAX_THREADS) n = MT_MAX_THREADS;
    return n;
}
#else
#include <pthread.h>
#include <unistd.h>

typedef pthread_t       mt_thread_t;
typedef pthread_mutex_t mt_mutex_t;
typedef pthread_cond_t  mt_cond_t;

static inline void mt_mutex_init(mt_mutex_t *m)    { pthread_mutex_init(m, NULL); }
static inline void mt_mutex_destroy(mt_mutex_t *m) { pthread_mutex_destroy(m); }
static inline void mt_mutex_lock(mt_mutex_t *m)    { pthread_mutex_lock(m); }
static inline void mt_mutex_unlock(mt_mutex_t *m)  { pthread_mutex_unlock(m); }
static inline void mt_cond_init(mt_cond_t *c)      { pthread_cond_init(c, NULL); }
static inline void mt_cond_destroy(mt_cond_t *c)   { pthread_cond_destroy(c); }
static inline void mt_cond_wait(mt_cond_t *c, mt_mutex_t *m) {
    pthread_cond_wait(c, m);
}
static inline void mt_cond_signal(mt_cond_t *c)    { pthread_cond_signal(c); }
static inline void mt_cond_broadcast(mt_cond_t *c) { pthread_cond_broadcast(c); }

int mt_default_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > MT_MAX_THREADS) n = MT_MAX_THREADS;
    return (int)n;
}
#endif

/* Isolate each worker descriptor on its own 64B cache line to avoid false sharing */
typedef struct {
    _Alignas(64) int y_start;
    int y_end;
    uint8_t pad[64 - 2 * sizeof(int)];
} WorkerSlot;

typedef struct {
    mt_mutex_t   mutex;
    mt_cond_t    work_cond;
    mt_cond_t    done_cond;
    mt_thread_t  threads[MT_MAX_THREADS];
    int          num_workers;    /* background threads (indices 1..pool_threads-1) */
    int          pool_threads;   /* total capacity including main calling thread */
    int          initialized;
    int          shutdown;
    int          atexit_registered;
    uint64_t     generation;
    int          pending;

    /* Per-dispatch snapshot captured under mutex before broadcasting */
    FilterType   filter;
    const uint8_t *src;
    uint8_t     *dst;
    int          w;
    int          h;
    int          brightness;
    int          contrast_pct;
    int          active_threads;
    FilterFunc   fn_std;
    BCFilterFunc fn_bc;
    MtBandCallback custom_fn;
    void          *custom_ctx;

    WorkerSlot   slots[MT_MAX_THREADS];
} MtThreadPool;

static MtThreadPool g_pool = {0};
static int g_default_threads = 0;
static size_t g_small_threshold = MT_DEFAULT_THRESHOLD;

void mt_set_default_threads(int nthreads) {
    if (nthreads <= 0) {
        nthreads = mt_default_threads();
    }
    if (nthreads > MT_MAX_THREADS) {
        nthreads = MT_MAX_THREADS;
    }
    g_default_threads = nthreads;
}

int mt_get_default_threads(void) {
    if (g_default_threads <= 0) {
        g_default_threads = mt_default_threads();
    }
    return g_default_threads;
}

void mt_set_small_threshold(size_t min_pixels) {
    g_small_threshold = min_pixels;
}

size_t mt_get_small_threshold(void) {
    return g_small_threshold;
}

static void invoke_slot_fn(FilterType filter, FilterFunc fn_std, BCFilterFunc fn_bc,
                           const uint8_t *src, uint8_t *dst,
                           int w, int h, int y_start, int y_end,
                           int brightness, int contrast_pct) {
    if (filter == FILTER_BRIGHTNESS_CONTRAST) {
        fn_bc(src, dst, w, h, y_start, y_end, brightness, contrast_pct);
    } else {
        fn_std(src, dst, w, h, y_start, y_end);
    }
}

static FilterFunc resolve_std_fn(FilterType filter) {
    switch (filter) {
        case FILTER_INVERT:   return g_filter_dispatch.invert;
        case FILTER_SOBEL:    return g_filter_dispatch.sobel;
        case FILTER_GAUSSIAN: return g_filter_dispatch.gaussian;
        case FILTER_SHARPEN:  return g_filter_dispatch.sharpen;
        default:              return NULL;
    }
}

static void compute_row_bands(int h, int active_threads, WorkerSlot *slots) {
    /* Snap interior band boundaries to multiples of 4 rows when h >= 4*T.
     * This balances 2x-unrolled SSE2 loops cleanly and keeps boundary rows
     * aligned with 64-byte cache lines for common strides (e.g. multiples of 16). */
    int align4 = (h >= active_threads * 4);
    int prev = 0;
    slots[0].y_start = 0;
    for (int t = 1; t < active_threads; t++) {
        int raw = (int)(((int64_t)t * (int64_t)h) / active_threads);
        int cut = align4 ? (((raw + 2) / 4) * 4) : raw;
        if (cut <= prev) {
            cut = prev + 1;
        }
        int max_cut = h - (active_threads - t);
        if (cut > max_cut) {
            cut = max_cut;
        }
        slots[t - 1].y_end = cut;
        slots[t].y_start = cut;
        prev = cut;
    }
    slots[active_threads - 1].y_end = h;
}

static void worker_loop(int worker_id) {
    uint64_t seen_gen = 0;

    for (;;) {
        mt_mutex_lock(&g_pool.mutex);
        while (!g_pool.shutdown &&
               (g_pool.generation == seen_gen || worker_id >= g_pool.active_threads)) {
            mt_cond_wait(&g_pool.work_cond, &g_pool.mutex);
        }
        if (g_pool.shutdown) {
            mt_mutex_unlock(&g_pool.mutex);
            break;
        }

        FilterType filter   = g_pool.filter;
        const uint8_t *src  = g_pool.src;
        uint8_t *dst        = g_pool.dst;
        int w               = g_pool.w;
        int h               = g_pool.h;
        int brightness      = g_pool.brightness;
        int contrast_pct    = g_pool.contrast_pct;
        int y_start         = g_pool.slots[worker_id].y_start;
        int y_end           = g_pool.slots[worker_id].y_end;
        FilterFunc fn_std   = g_pool.fn_std;
        BCFilterFunc fn_bc  = g_pool.fn_bc;
        MtBandCallback cfn  = g_pool.custom_fn;
        void *cctx          = g_pool.custom_ctx;
        seen_gen            = g_pool.generation;
        mt_mutex_unlock(&g_pool.mutex);

        if (cfn) {
            cfn(y_start, y_end, cctx);
        } else {
            invoke_slot_fn(filter, fn_std, fn_bc, src, dst, w, h,
                           y_start, y_end, brightness, contrast_pct);
        }

        mt_mutex_lock(&g_pool.mutex);
        g_pool.pending--;
        if (g_pool.pending == 0) {
            mt_cond_signal(&g_pool.done_cond);
        }
        mt_mutex_unlock(&g_pool.mutex);
    }
}

#ifdef _WIN32
static unsigned __stdcall worker_trampoline(void *arg) {
    int id = (int)(intptr_t)arg;
    worker_loop(id);
    return 0;
}
#else
static void *worker_trampoline(void *arg) {
    int id = (int)(intptr_t)arg;
    worker_loop(id);
    return NULL;
}
#endif

void mt_pool_shutdown(void) {
    if (!g_pool.initialized) {
        return;
    }

    mt_mutex_lock(&g_pool.mutex);
    g_pool.shutdown = 1;
    mt_cond_broadcast(&g_pool.work_cond);
    mt_mutex_unlock(&g_pool.mutex);

    for (int i = 0; i < g_pool.num_workers; i++) {
#ifdef _WIN32
        WaitForSingleObject(g_pool.threads[i], INFINITE);
        CloseHandle(g_pool.threads[i]);
#else
        pthread_join(g_pool.threads[i], NULL);
#endif
    }

    mt_cond_destroy(&g_pool.done_cond);
    mt_cond_destroy(&g_pool.work_cond);
    mt_mutex_destroy(&g_pool.mutex);

    g_pool.num_workers = 0;
    g_pool.pool_threads = 0;
    g_pool.initialized = 0;
    g_pool.shutdown = 0;
}

int mt_pool_init(int nthreads) {
    if (nthreads <= 0) {
        nthreads = mt_get_default_threads();
    }
    if (nthreads > MT_MAX_THREADS) {
        nthreads = MT_MAX_THREADS;
    }

    if (g_pool.initialized && g_pool.pool_threads >= nthreads) {
        return 0;
    }

    if (g_pool.initialized) {
        mt_pool_shutdown();
    }

    mt_mutex_init(&g_pool.mutex);
    mt_cond_init(&g_pool.work_cond);
    mt_cond_init(&g_pool.done_cond);
    g_pool.num_workers = nthreads - 1;
    g_pool.pool_threads = nthreads;
    g_pool.shutdown = 0;
    g_pool.generation = 0;
    g_pool.pending = 0;
    g_pool.active_threads = 0;
    g_pool.initialized = 1;

    if (!g_pool.atexit_registered) {
        atexit(mt_pool_shutdown);
        g_pool.atexit_registered = 1;
    }

    for (int i = 0; i < g_pool.num_workers; i++) {
        int worker_id = i + 1;
#ifdef _WIN32
        uintptr_t hth = _beginthreadex(NULL, 0, worker_trampoline,
                                       (void *)(intptr_t)worker_id, 0, NULL);
        if (hth == 0) {
            fprintf(stderr, "mt_pool_init: failed to create worker thread %d\n", worker_id);
            g_pool.num_workers = i;
            mt_pool_shutdown();
            return -1;
        }
        g_pool.threads[i] = (HANDLE)hth;
#else
        if (pthread_create(&g_pool.threads[i], NULL, worker_trampoline,
                           (void *)(intptr_t)worker_id) != 0) {
            fprintf(stderr, "mt_pool_init: failed to create pthread %d\n", worker_id);
            g_pool.num_workers = i;
            mt_pool_shutdown();
            return -1;
        }
#endif
    }

    return 0;
}

void run_filter_mt_ex(FilterType filter, const uint8_t *src, uint8_t *dst,
                      int w, int h, int brightness, int contrast_pct,
                      int nthreads) {
    if (!src || !dst || w <= 0 || h <= 0) {
        return;
    }
    if (!g_filter_dispatch.initialized) {
        filter_dispatch_init(SIMD_TIER_AUTO);
    }

    int req = (nthreads > 0) ? nthreads : mt_get_default_threads();
    if (req > MT_MAX_THREADS) {
        req = MT_MAX_THREADS;
    }

    /* Small-image guard: avoid thread wakeup overhead on tiny images */
    size_t pixels = (size_t)w * (size_t)h;
    int active = (pixels < g_small_threshold) ? 1 : req;
    if (active > h) {
        active = h;
    }

    if (active <= 1) {
        filter_dispatch_apply(filter, src, dst, w, h, 0, h, brightness, contrast_pct);
        return;
    }

    if (mt_pool_init(active) != 0) {
        filter_dispatch_apply(filter, src, dst, w, h, 0, h, brightness, contrast_pct);
        return;
    }

    FilterFunc fn_std  = resolve_std_fn(filter);
    BCFilterFunc fn_bc = g_filter_dispatch.brightness_contrast;

    mt_mutex_lock(&g_pool.mutex);
    compute_row_bands(h, active, g_pool.slots);
    g_pool.filter         = filter;
    g_pool.src            = src;
    g_pool.dst            = dst;
    g_pool.w              = w;
    g_pool.h              = h;
    g_pool.brightness     = brightness;
    g_pool.contrast_pct   = contrast_pct;
    g_pool.active_threads = active;
    g_pool.fn_std         = fn_std;
    g_pool.fn_bc          = fn_bc;
    g_pool.custom_fn      = NULL;
    g_pool.custom_ctx     = NULL;
    g_pool.pending        = active - 1;
    g_pool.generation++;

    int y0 = g_pool.slots[0].y_start;
    int y1 = g_pool.slots[0].y_end;
    mt_cond_broadcast(&g_pool.work_cond);
    mt_mutex_unlock(&g_pool.mutex);

    /* Main thread processes band 0 concurrently with workers 1..active-1 */
    invoke_slot_fn(filter, fn_std, fn_bc, src, dst, w, h,
                   y0, y1, brightness, contrast_pct);

    mt_mutex_lock(&g_pool.mutex);
    while (g_pool.pending > 0) {
        mt_cond_wait(&g_pool.done_cond, &g_pool.mutex);
    }
    mt_mutex_unlock(&g_pool.mutex);
}

void run_filter_mt(FilterType filter, const uint8_t *src, uint8_t *dst,
                   int w, int h, int nthreads) {
    run_filter_mt_ex(filter, src, dst, w, h, 0, 100, nthreads);
}

void mt_parallel_for_rows(int w, int h, int nthreads,
                          MtBandCallback fn, void *ctx) {
    if (!fn || w <= 0 || h <= 0) {
        return;
    }
    int req = (nthreads > 0) ? nthreads : mt_get_default_threads();
    if (req > MT_MAX_THREADS) {
        req = MT_MAX_THREADS;
    }

    size_t pixels = (size_t)w * (size_t)h;
    int active = (pixels < g_small_threshold) ? 1 : req;
    if (active > h) {
        active = h;
    }

    if (active <= 1 || mt_pool_init(active) != 0) {
        fn(0, h, ctx);
        return;
    }

    mt_mutex_lock(&g_pool.mutex);
    compute_row_bands(h, active, g_pool.slots);
    g_pool.active_threads = active;
    g_pool.custom_fn      = fn;
    g_pool.custom_ctx     = ctx;
    g_pool.pending        = active - 1;
    g_pool.generation++;

    int y0 = g_pool.slots[0].y_start;
    int y1 = g_pool.slots[0].y_end;
    mt_cond_broadcast(&g_pool.work_cond);
    mt_mutex_unlock(&g_pool.mutex);

    fn(y0, y1, ctx);

    mt_mutex_lock(&g_pool.mutex);
    while (g_pool.pending > 0) {
        mt_cond_wait(&g_pool.done_cond, &g_pool.mutex);
    }
    mt_mutex_unlock(&g_pool.mutex);
}

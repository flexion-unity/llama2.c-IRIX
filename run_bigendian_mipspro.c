/* Inference for Llama-2 Transformer model in pure C 
   Based on code by Andrej (2023) https://github.com/karpathy/llama2.c
   
   Modified by flexion for IRIX/MIPS.

   2026-12-10 - Faster: packed weights, 8-row matmul kernel, persistent pinned threads, NUMA placement,
                no classifier for prompt tokens. Fixed prompt encoding and tokenizer scores.
   2024-08-17 - modified by flexion for MIPSpro compiler. big endian.
   2024-02-27 - modified by flexion for big endian support on IRIX
   2024-03-08 - added pthread to matmul(). use "-c" parameter to define thread count
   2024-03-09 - Small performance improvement in matmul()
   2024-03-15 - Benchmark mode added '-m benchmark' with optional max. thread count -c

   Download the model:
   $ wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
   
   compile with mipspro
   
   ./run stories15M.bin

   By default one thread per online CPU is used. 
   Set another number with the '-c' parameter.

*/

#include <ctype.h>
#include <fcntl.h>
#include <malloc.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

double g_toks;
int CPU_COUNT = 0;  // number of threads, -c option. 0 = one per online CPU
int silent = 0;  // suppress chat output (in benchmark mode)

// The model and tokenizer files are little endian. On big endian hosts (IRIX) every
// 32-bit value has to be swapped whiledozendozendozen loading. Little endian hosts are only supported
// so the program can be tested off-target.
#if defined(__sgi) || defined(_MIPSEB) || defined(__MIPSEB__) || \
    (defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
#define LE32(u) ((((u) & 0xFFu) << 24) | (((u) & 0xFF00u) << 8) | (((u) >> 8) & 0xFF00u) | ((u) >> 24))
#else
#define LE32(u) (u)
#endif

#ifdef _SC_NPROC_ONLN
#define SC_ONLINE_CPUS _SC_NPROC_ONLN  // IRIX
#else
#define SC_ONLINE_CPUS _SC_NPROCESSORS_ONLN
#endif

static int le_int(int value) {
    unsigned int u = (unsigned int)value;
    return (int)LE32(u);
}

// swap the integer representation, so the bits never pass through float arithmetic
static float le_float(unsigned int u) {
    union {
        unsigned int u;
        float f;
    } bits;
    bits.u = LE32(u);
    return bits.f;
}

static void load_weights(float* out, const unsigned int* raw, int count) {
    int i;
    for (i = 0; i < count; i++) {
        out[i] = le_float(raw[i]);
    }
}

// zeroed, page aligned memory. Unlike malloc this never recycles pages that were already
// placed on some NUMA node, and munmap() really gives it back.
static void* map_pages(size_t size) {
    void* mem;
    int fd = open("/dev/zero", O_RDWR);
    if (fd == -1) {
        fprintf(stderr, "cannot open /dev/zero\n");
        exit(EXIT_FAILURE);
    }
    mem = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mem == MAP_FAILED) {
        fprintf(stderr, "out of memory (%lu bytes)\n", (unsigned long)size);
        exit(EXIT_FAILURE);
    }
    return mem;
}

// ----------------------------------------------------------------------------
// Thread pool
//
// The workers live as long as the program. A token needs about 30 parallel sections, far
// too many to create threads for each. The calling thread takes part as number 0.
//
// Every worker has its own start and done flag, each alone in a 128 byte L2 line and
// written by one thread only, so no locks or atomic instructions are needed.

#define CACHE_LINE 128
#define MAX_THREADS 1024

#if defined(__ATOMIC_ACQUIRE)
#define LOAD_FLAG(f) __atomic_load_n(&(f), __ATOMIC_ACQUIRE)
#define STORE_FLAG(f, v) __atomic_store_n(&(f), (v), __ATOMIC_RELEASE)
#else
#if defined(__GNUC__)
#define MEMORY_BARRIER() __asm__ __volatile__("sync" : : : "memory")
#else
#define MEMORY_BARRIER() __synchronize()  // MIPSpro intrinsic, see sync(3C)
#endif
static int load_flag(volatile int* f) {
    int v = *f;
    MEMORY_BARRIER();
    return v;
}
static void store_flag(volatile int* f, int v) {
    MEMORY_BARRIER();
    *f = v;
}
#define LOAD_FLAG(f) load_flag(&(f))
#define STORE_FLAG(f, v) store_flag(&(f), (v))
#endif

typedef void (*Task)(void* arg, int thread);

typedef struct {
    volatile int start;  // number of the last section this worker has to run
    char pad1[CACHE_LINE - sizeof(int)];
    volatile int done;  // number of the last section this worker has finished
    char pad2[CACHE_LINE - sizeof(int)];
    pthread_t thread;
    char pad3[CACHE_LINE - sizeof(pthread_t)];
} Worker;

static struct {
    Worker* workers;  // [0] is unused, that's the calling thread
    int threads;
    int section;
    int spins;
    Task task;  // NULL tells the workers to exit
    void* arg;
} pool;

static int online_cpus(void) {
    int n = (int)sysconf(SC_ONLINE_CPUS);
    return n > 0 ? n : 1;
}

// Pin the calling thread. Uses the CPUs starting at $LLAMA_FIRST_CPU (default 0), or
// none if that is negative. Failure is harmless, the thread just stays unpinned.
static void pin_thread(int thread) {
#if defined(__sgi) && defined(PTHREAD_SCOPE_BOUND_NP)
    char* first = getenv("LLAMA_FIRST_CPU");
    int cpu = first ? atoi(first) : 0;
    if (cpu >= 0 && pool.threads <= online_cpus()) {
        pthread_setrunon_np(cpu + thread);
    }
#else
    (void)thread;
#endif
}

// By default IRIX multiplexes pthreads onto a few kernel threads. Bound threads have
// their own, which is also a requirement for pinning them.
static void create_thread(pthread_t* thread, void* (*run)(void*), void* arg) {
    pthread_attr_t attr;
    int err;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 1024 * 1024);
#if defined(__sgi) && defined(PTHREAD_SCOPE_BOUND_NP)
    pthread_attr_setscope(&attr, PTHREAD_SCOPE_BOUND_NP);
#endif
    err = pthread_create(thread, &attr, run, arg);
    if (err) {
        err = pthread_create(thread, NULL, run, arg);
    }
    pthread_attr_destroy(&attr);
    if (err) {
        fprintf(stderr, "cannot create thread: %s\n", strerror(err));
        exit(EXIT_FAILURE);
    }
}

#define YIELDS 20000

// Wait until (flag == value) is equal to wanted, return the flag. Spins first, because most sections follow
// each other within microseconds. A worker that has been idle for long goes to sleep, so a
// chat waiting for input does not keep all CPUs busy.
static int wait_flag(volatile int* flag, int value, int wanted, int may_sleep) {
    int tries = 0;
    int current;
    while (((current = LOAD_FLAG(*flag)) == value) != wanted) {
        if (tries < pool.spins) {
            tries++;
        } else if (!may_sleep || tries < pool.spins + YIELDS) {
            if (may_sleep) tries++;
            sched_yield();
        } else {
            struct timespec ms;
            ms.tv_sec = 0;
            ms.tv_nsec = 1000000;
            nanosleep(&ms, NULL);
        }
    }
    return current;
}

static void* worker_main(void* arg) {
    Worker* self = arg;
    int thread = (int)(self - pool.workers);
    int section = 0;
    pin_thread(thread);
    for (;;) {
        section = wait_flag(&self->start, section, 0, 1);
        if (pool.task == NULL) {
            return NULL;
        }
        pool.task(pool.arg, thread);
        STORE_FLAG(self->done, section);
    }
}

// run task(arg, 0..count-1), one call per thread, and wait for all of them
static void run_parallel(Task task, void* arg, int count) {
    int i;
    if (count > 1) {
        pool.task = task;
        pool.arg = arg;
        pool.section++;
        for (i = 1; i < count; i++) {
            STORE_FLAG(pool.workers[i].start, pool.section);
        }
    }
    task(arg, 0);
    if (count > 1) {
        for (i = 1; i < count; i++) {
            wait_flag(&pool.workers[i].done, pool.section, 1, 0);
        }
    }
}

static void stop_pool(void) {
    int i;
    if (pool.threads > 1) {
        pool.task = NULL;
        pool.section++;
        for (i = 1; i < pool.threads; i++) {
            STORE_FLAG(pool.workers[i].start, pool.section);
        }
        for (i = 1; i < pool.threads; i++) {
            pthread_join(pool.workers[i].thread, NULL);
        }
        free(pool.workers);
    }
    pool.workers = NULL;
    pool.threads = 1;
}

static void start_pool(int threads) {
    int i;
    pool.threads = threads;
    pool.section = 0;
    // spinning is pointless if the thread we wait for needs our CPU
    pool.spins = threads > online_cpus() ? 0 : 20000;
    if (threads < 2) return;
    pool.workers = memalign(CACHE_LINE, threads * sizeof(Worker));
    if (!pool.workers) {
        fprintf(stderr, "malloc failed!\n");
        exit(EXIT_FAILURE);
    }
    memset(pool.workers, 0, threads * sizeof(Worker));
#ifdef __sgi
    pthread_setconcurrency(threads);  // only matters if bound threads are not available
#endif
    for (i = 1; i < threads; i++) {
        create_thread(&pool.workers[i].thread, worker_main, &pool.workers[i]);
    }
    pin_thread(0);
}

// ----------------------------------------------------------------------------
// Packed matrices
//
// Rows are stored in panels of 8, interleaved by column: w[0][j] w[1][j] .. w[7][j].
// One column of a panel is 32 bytes (an R10000 L1 line), four are one 128 byte L2 line,
// so a matrix is read as a single sequential stream. The last panel is zero padded.

#define PANEL 8

// How many floats to prefetch ahead, 32 are one L2 line. 0 disables prefetching.
// MIPSpro does not prefetch the weights by itself, whatever -LNO:prefetch says. An R14000
// needs about 40 cycles to process a line, but 200 to get it from memory.
#ifndef PREFETCH_AHEAD
#if defined(__GNUC__)
#define PREFETCH_AHEAD 128
#elif defined(__mips) && __mips >= 4
#define PREFETCH_AHEAD 256
#else
#define PREFETCH_AHEAD 0  // no prefetch instruction before MIPS IV
#endif
#endif

typedef struct {
    int rows;
    int cols;
    const unsigned int* raw;  // little endian, row by row, in the mapped model file
    float** part;             // each thread's packed panels in host byte order
} Matrix;

static int matrix_panels(const Matrix* m) {
    return (m->rows + PANEL - 1) / PANEL;
}

// Waking a thread has to pay off: each one gets at least this many multiply-adds
#ifndef MIN_THREAD_WORK
#define MIN_THREAD_WORK 8192
#endif

static int limit_threads(int units, double work) {
    int n = pool.threads;
    if (n > units) n = units;
    if (n * (double)MIN_THREAD_WORK > work) n = (int)(work / MIN_THREAD_WORK);
    return n > 0 ? n : 1;
}

// The assignment of panels to threads never changes, so each CPU finds its part of the
// weights in its own cache, if the cache is large enough.
static int matrix_threads(const Matrix* m) {
    return limit_threads(matrix_panels(m), (double)m->rows * m->cols);
}

static int first_panel(const Matrix* m, int thread, int threads) {
    return (int)((double)matrix_panels(m) * thread / threads);
}

static size_t panel_floats(const Matrix* m) {
    return (size_t)m->cols * PANEL;
}

static void pack_panels(const Matrix* m, float* out, int first, int last) {
    int p;
    int j;
    int k;
    for (p = first; p < last; p++) {
        const unsigned int* row = m->raw + (size_t)p * PANEL * m->cols;
        int rows = m->rows - p * PANEL;
        if (rows > PANEL) rows = PANEL;
        for (j = 0; j < m->cols; j++) {
            for (k = 0; k < rows; k++) {
                out[k] = le_float(row[(size_t)k * m->cols + j]);
            }
            for (; k < PANEL; k++) {
                out[k] = 0.0f;
            }
            out += PANEL;
        }
    }
}

// Compute the output rows of panels first..last-1; w points to panel "first".
// By far most of the time is spent here. Eight independent sums keep the madd pipeline
// busy, and x[j] is loaded once for eight rows: 9 loads per 8 madds instead of 16.
static void mul_panels(const Matrix* m, const float* w, float* xout, const float* x, int first, int last) {
    int n = m->cols;
    int p;
    int j;
    int k;
    for (p = first; p < last; p++) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        float xj;
        float* out = xout + p * PANEL;
        int rows = m->rows - p * PANEL;
#if PREFETCH_AHEAD > 0
        const float* ahead = w + PREFETCH_AHEAD;
#endif
#define COLUMN(c)                   \
    xj = x[j + (c)];                \
    s0 += w[(j + (c)) * 8 + 0] * xj; \
    s1 += w[(j + (c)) * 8 + 1] * xj; \
    s2 += w[(j + (c)) * 8 + 2] * xj; \
    s3 += w[(j + (c)) * 8 + 3] * xj; \
    s4 += w[(j + (c)) * 8 + 4] * xj; \
    s5 += w[(j + (c)) * 8 + 5] * xj; \
    s6 += w[(j + (c)) * 8 + 6] * xj; \
    s7 += w[(j + (c)) * 8 + 7] * xj;
        j = 0;
#if PREFETCH_AHEAD > 0
        for (; j + 4 <= n; j += 4) {
#ifdef __GNUC__
            __builtin_prefetch(ahead + j * 8);
#else
#pragma prefetch_ref = ahead[j * 8], kind = rd
#endif
            COLUMN(0)
            COLUMN(1)
            COLUMN(2)
            COLUMN(3)
        }
#endif
        for (; j < n; j++) {
            COLUMN(0)
        }
#undef COLUMN
        if (rows >= PANEL) {
            out[0] = s0;
            out[1] = s1;
            out[2] = s2;
            out[3] = s3;
            out[4] = s4;
            out[5] = s5;
            out[6] = s6;
            out[7] = s7;
        } else {
            float tail[PANEL];
            tail[0] = s0;
            tail[1] = s1;
            tail[2] = s2;
            tail[3] = s3;
            tail[4] = s4;
            tail[5] = s5;
            tail[6] = s6;
            tail[7] = s7;
            for (k = 0; k < rows; k++) {
                out[k] = tail[k];
            }
        }
        w += n * PANEL;
    }
}

// ----------------------------------------------------------------------------
// Transformer model

typedef struct {
    int dim;         // transformer dimension
    int hidden_dim;  // for ffn layers
    int n_layers;    // number of layers
    int n_heads;     // number of query heads
    int n_kv_heads;  // number of key/value heads (can be < query heads because of multiquery)
    int vocab_size;  // vocabulary size, usually 256 (byte-level)
    int seq_len;     // max sequence length
} Config;

typedef struct {
    // token embedding table (vocab_size, dim), left in the mapped file. rows are converted on use
    const unsigned int* token_embedding_table;
    // weights for rmsnorms
    float* rms_att_weight;    // (layer, dim) rmsnorm weights
    float* rms_ffn_weight;    // (layer, dim)
    float* rms_final_weight;  // (dim,)
    // weights for matmuls in the order forward() uses them: LAYER_MATRICES per layer, see the
    // enum below, and the classifier. note dim == n_heads * head_size
    //   wq (dim, n_heads * head_size)   wk, wv (dim, n_kv_heads * head_size)
    //   wo (n_heads * head_size, dim)   w1, w3 (hidden_dim, dim)   w2 (dim, hidden_dim)
    Matrix* matrices;
    int n_matrices;
    Matrix* wcls;  // classifier weights for the logits. may share the embedding table
    // packed matrices, see pack_weights()
    int parts;  // number of threads they are packed for
    float** part_table;
    float** arena;
    size_t* arena_size;
} TransformerWeights;

typedef struct {
    // current wave of activations
    float* x;       // activation at current time stamp (dim,)
    float* xb;      // same, but inside a residual branch (dim,)
    float* xb2;     // an additional buffer just for convenience (dim,)
    float* hb;      // buffer for hidden dimension in the ffn (hidden_dim,)
    float* hb2;     // buffer for hidden dimension in the ffn (hidden_dim,)
    float* hb3;     // buffer for hidden dimension in the ffn (hidden_dim,)
    float* q;       // query (dim,)
    float* k;       // key (kv_dim,)
    float* v;       // value (kv_dim,)
    float* freq;    // RoPE frequencies (head_size / 2,)
    float* fcr;     // RoPE rotation at the current position (head_size / 2,)
    float* fci;
    float* att;     // buffer for scores/attention values (n_heads, seq_len)
    float* logits;  // output logits
    // kv cache
    float* key_cache;    // (layer, n_kv_heads, seq_len, head_size)
    float* value_cache;  // (layer, n_kv_heads, seq_len, head_size)
    size_t cache_size;   // of each of them, in bytes
} RunState;

typedef struct {
    Config config;               // the hyperparameters of the architecture (the blueprint)
    TransformerWeights weights;  // the weights of the model
    RunState state;              // buffers for the "wave" of activations in the forward pass
    // some more state needed to properly clean up the memory mapping (sigh)
    int fd;             // file descriptor for memory mapping
    float* data;        // memory mapped data pointer
    ssize_t file_size;  // size of the checkpoint file in bytes
} Transformer;

// Starts on its own L2 line, so that threads writing to different buffers do not interfere
static float* float_buffer(size_t count) {
    float* mem = memalign(CACHE_LINE, count * sizeof(float));
    if (!mem) {
        fprintf(stderr, "malloc failed!\n");
        exit(EXIT_FAILURE);
    }
    memset(mem, 0, count * sizeof(float));
    return mem;
}

void malloc_run_state(RunState* s, Config* p) {
    int i;
    int head_size = p->dim / p->n_heads;
    int kv_dim = p->n_kv_heads * head_size;
    s->x = float_buffer(p->dim);
    s->xb = float_buffer(p->dim);
    s->xb2 = float_buffer(p->dim);
    s->hb = float_buffer(p->hidden_dim);
    s->hb2 = float_buffer(p->hidden_dim);
    s->hb3 = float_buffer(p->hidden_dim);
    s->q = float_buffer(p->dim);
    s->k = float_buffer(kv_dim);
    s->v = float_buffer(kv_dim);
    s->freq = float_buffer(head_size / 2);
    s->fcr = float_buffer(head_size / 2);
    s->fci = float_buffer(head_size / 2);
    // not touched here, see pack_task()
    s->cache_size = (size_t)p->n_layers * p->seq_len * kv_dim * sizeof(float);
    s->key_cache = map_pages(s->cache_size);
    s->value_cache = map_pages(s->cache_size);
    s->att = float_buffer((size_t)p->n_heads * p->seq_len);
    s->logits = float_buffer(p->vocab_size);
    for (i = 0; i < head_size / 2; i++) {
        s->freq[i] = 1.0f / powf(10000.0f, (2 * i) / (float)head_size);
    }
}

void free_run_state(RunState* s) {
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->hb2);
    free(s->hb3);
    free(s->q);
    free(s->k);
    free(s->v);
    free(s->freq);
    free(s->fcr);
    free(s->fci);
    free(s->att);
    free(s->logits);
    munmap((void*)s->key_cache, s->cache_size);
    munmap((void*)s->value_cache, s->cache_size);
}

static void* checked_malloc(size_t size) {
    void* mem = malloc(size);
    if (!mem) {
        fprintf(stderr, "malloc failed!\n");
        exit(EXIT_FAILURE);
    }
    return mem;
}

// describe the matrices of all layers, stored one after the other at ptr
static const unsigned int* map_matrices(Matrix* first, int stride, int count, int rows, int cols,
                                        const unsigned int* ptr) {
    int l;
    for (l = 0; l < count; l++) {
        Matrix* m = first + l * stride;
        m->rows = rows;
        m->cols = cols;
        m->raw = ptr;
        m->part = NULL;
        ptr += (size_t)rows * cols;
    }
    return ptr;
}

// order within a layer, as used by forward()
enum { WQ, WK, WV, WO, W1, W3, W2, LAYER_MATRICES };

static void map_weights(TransformerWeights* w, Config* p, const unsigned int* ptr, int shared_weights) {
    int head_size = p->dim / p->n_heads;
    int kv_dim = p->n_kv_heads * head_size;
    int layers = p->n_layers;
    int count = layers * p->dim;
    Matrix* m;

    w->parts = 0;
    w->n_matrices = layers * LAYER_MATRICES + 1;
    w->matrices = m = checked_malloc(w->n_matrices * sizeof(Matrix));
    w->wcls = m + layers * LAYER_MATRICES;
    w->rms_att_weight = checked_malloc(count * sizeof(float));
    w->rms_ffn_weight = checked_malloc(count * sizeof(float));
    w->rms_final_weight = checked_malloc(p->dim * sizeof(float));

    // this is the order in the file
    w->token_embedding_table = ptr;
    ptr += (size_t)p->vocab_size * p->dim;
    load_weights(w->rms_att_weight, ptr, count);
    ptr += count;
    ptr = map_matrices(m + WQ, LAYER_MATRICES, layers, p->dim, p->dim, ptr);
    ptr = map_matrices(m + WK, LAYER_MATRICES, layers, kv_dim, p->dim, ptr);
    ptr = map_matrices(m + WV, LAYER_MATRICES, layers, kv_dim, p->dim, ptr);
    ptr = map_matrices(m + WO, LAYER_MATRICES, layers, p->dim, p->dim, ptr);
    load_weights(w->rms_ffn_weight, ptr, count);
    ptr += count;
    ptr = map_matrices(m + W1, LAYER_MATRICES, layers, p->hidden_dim, p->dim, ptr);
    ptr = map_matrices(m + W2, LAYER_MATRICES, layers, p->dim, p->hidden_dim, ptr);
    ptr = map_matrices(m + W3, LAYER_MATRICES, layers, p->hidden_dim, p->dim, ptr);
    load_weights(w->rms_final_weight, ptr, p->dim);
    ptr += p->dim;
    ptr += p->seq_len * head_size / 2;  // skip what used to be freq_cis_real (for RoPE)
    ptr += p->seq_len * head_size / 2;  // skip what used to be freq_cis_imag (for RoPE)
    map_matrices(w->wcls, 1, 1, p->vocab_size, p->dim, shared_weights ? w->token_embedding_table : ptr);
}

// Each thread packs the panels it is going to multiply into memory of its own. IRIX places
// a page on the node of the CPU that touches it first, so on Origin and NUMAlink systems
// every CPU reads its weights from local memory. They are stored in the order of use.
static void pack_task(void* arg, int thread) {
    Transformer* t = arg;
    TransformerWeights* w = &t->weights;
    Config* p = &t->config;
    size_t head_cache = (size_t)p->seq_len * (p->dim / p->n_heads);
    size_t floats = 0;
    float* out = NULL;
    int pass;
    int i;
    int h;
    int l;
    for (pass = 0; pass < 2; pass++) {  // measure, then pack
        for (i = 0; i < w->n_matrices; i++) {
            Matrix* m = &w->matrices[i];
            int threads = matrix_threads(m);
            int first;
            int last;
            if (thread >= threads) continue;
            first = first_panel(m, thread, threads);
            last = first_panel(m, thread + 1, threads);
            if (pass == 0) {
                floats += (last - first) * panel_floats(m);
            } else {
                m->part[thread] = out;
                pack_panels(m, out, first, last);
                out += (last - first) * panel_floats(m);
            }
        }
        if (pass == 0) {
            if (floats == 0) break;
            w->arena_size[thread] = floats * sizeof(float);
            w->arena[thread] = out = map_pages(w->arena_size[thread]);
        }
    }
    // same for the kv cache of the attention heads this thread works on
    for (h = 0; h < p->n_kv_heads; h++) {
        int threads = pool.threads < p->n_heads ? pool.threads : p->n_heads;
        int head = h * (p->n_heads / p->n_kv_heads);
        if (head < p->n_heads * thread / threads || head >= p->n_heads * (thread + 1) / threads) continue;
        for (l = 0; l < p->n_layers; l++) {
            size_t at = ((size_t)l * p->n_kv_heads + h) * head_cache;
            memset(t->state.key_cache + at, 0, head_cache * sizeof(float));
            memset(t->state.value_cache + at, 0, head_cache * sizeof(float));
        }
    }
}

static void free_packed(TransformerWeights* w) {
    int i;
    for (i = 0; i < w->parts; i++) {
        if (w->arena[i]) munmap((void*)w->arena[i], w->arena_size[i]);
    }
    free(w->arena);
    free(w->arena_size);
    free(w->part_table);
    w->parts = 0;
}

// has to be called again whenever the number of threads changes
static void pack_weights(Transformer* t) {
    TransformerWeights* w = &t->weights;
    int i;
    if (w->parts) free_packed(w);
    w->parts = pool.threads;
    w->part_table = checked_malloc((size_t)w->n_matrices * w->parts * sizeof(float*));
    w->arena = checked_malloc(w->parts * sizeof(float*));
    w->arena_size = checked_malloc(w->parts * sizeof(size_t));
    for (i = 0; i < w->parts; i++) {
        w->arena[i] = NULL;
    }
    for (i = 0; i < w->n_matrices; i++) {
        w->matrices[i].part = w->part_table + (size_t)i * w->parts;
    }
    run_parallel(pack_task, t, pool.threads);
}

static void free_weights(TransformerWeights* w) {
    free_packed(w);
    free(w->matrices);
    free(w->rms_att_weight);
    free(w->rms_ffn_weight);
    free(w->rms_final_weight);
}

void read_checkpoint(char* checkpoint, Config* config, TransformerWeights* weights,
                     int* fd, float** data, ssize_t* file_size) {
    int shared_weights;
    FILE* file = fopen(checkpoint, "rb");
    if (!file) {
        fprintf(stderr, "Couldn't open file %s\n", checkpoint);
        exit(EXIT_FAILURE);
    }
    // read in the config header
    if (fread(config, sizeof(Config), 1, file) != 1) {
        exit(EXIT_FAILURE);
    }
    config->dim = le_int(config->dim);
    config->hidden_dim = le_int(config->hidden_dim);
    config->n_layers = le_int(config->n_layers);
    config->n_heads = le_int(config->n_heads);
    config->n_kv_heads = le_int(config->n_kv_heads);
    config->vocab_size = le_int(config->vocab_size);
    config->seq_len = le_int(config->seq_len);
    // negative vocab size is hacky way of signaling unshared weights. bit yikes.
    shared_weights = config->vocab_size > 0 ? 1 : 0;
    config->vocab_size = abs(config->vocab_size);
    // figure out the file size
    fseek(file, 0, SEEK_END);  // move file pointer to end of file
    *file_size = ftell(file);  // get the file size, in bytes
    fclose(file);

    // memory map the Transformer weights into the data pointer
    *fd = open(checkpoint, O_RDONLY);  // open in read only mode
    if (*fd == -1) {
        fprintf(stderr, "%s open failed!\n", checkpoint);
        exit(EXIT_FAILURE);
    }
    *data = mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, *fd, 0);
    if (*data == MAP_FAILED) {
        fprintf(stderr, "%s transformer-weights mmap failed!\n", checkpoint);
        exit(EXIT_FAILURE);
    }
    map_weights(weights, config, (const unsigned int*)((char*)*data + sizeof(Config)), shared_weights);
}

void build_transformer(Transformer* t, char* checkpoint_path) {
    // read in the Config and the Weights from the checkpoint
    read_checkpoint(checkpoint_path, &t->config, &t->weights, &t->fd, &t->data, &t->file_size);
    // allocate the RunState buffers
    malloc_run_state(&t->state, &t->config);
    pack_weights(t);
}

void free_transformer(Transformer* t) {
    // close the memory mapping
    if (t->data != MAP_FAILED) {
        munmap((void*)t->data, t->file_size);
    }
    if (t->fd != -1) {
        close(t->fd);
    }
    free_weights(&t->weights);
    // free the RunState buffers
    free_run_state(&t->state);
}

// ----------------------------------------------------------------------------
// neural net blocks; the dynamics of the Transformer

void rmsnorm(float* o, float* x, float* weight, int size) {
    // calculate sum of squares
    int j;
    float ss = 0.0f;
    for (j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    // normalize and scale
    for (j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

typedef struct {
    float* x;
    int size;
    int threads;
    float max_val;
} ExpArgs;

static void exp_task(void* arg, int thread) {
    ExpArgs* a = arg;
    float* x = a->x;
    float max_val = a->max_val;
    int first = (int)((double)a->size * thread / a->threads);
    int last = (int)((double)a->size * (thread + 1) / a->threads);
    int i;
    // separate loops, so MIPSpro can replace expf() with its vector version
    for (i = first; i < last; i++) {
        x[i] -= max_val;
    }
    for (i = first; i < last; i++) {
        x[i] = expf(x[i]);
    }
}

// threads must be 1 if called from within a parallel section
void softmax(float* x, int size, int threads) {
    // find max value (for numerical stability)
    int i;
    float sum;
    float scale;
    ExpArgs args;
    float max_val = x[0];
    for (i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    // exp and sum
    args.x = x;
    args.size = size;
    args.threads = threads;
    args.max_val = max_val;
    if (threads > 1) {
        run_parallel(exp_task, &args, threads);
    } else {
        exp_task(&args, 0);
    }
    sum = 0.0f;
    for (i = 0; i < size; i++) {
        sum += x[i];
    }
    // normalize. one divide instead of one per element, they are not pipelined
    scale = 1.0f / sum;
    for (i = 0; i < size; i++) {
        x[i] *= scale;
    }
}

// this thread's part of xout = m * x
static void matmul_part(const Matrix* m, float* xout, const float* x, int thread) {
    int threads = matrix_threads(m);
    int first;
    if (thread >= threads) return;
    first = first_panel(m, thread, threads);
    mul_panels(m, m->part[thread], xout, x, first, first_panel(m, thread + 1, threads));
}

// RoPE relative positional encoding: complex-valued rotation of each head
static void rotate(float* vec, int heads, int head_size, const float* fcr, const float* fci) {
    int h;
    int i;
    for (h = 0; h < heads; h++) {
        for (i = 0; i < head_size / 2; i++) {
            float v0 = vec[2 * i];
            float v1 = vec[2 * i + 1];
            vec[2 * i] = v0 * fcr[i] - v1 * fci[i];
            vec[2 * i + 1] = v0 * fci[i] + v1 * fcr[i];
        }
        vec += head_size;
    }
}

// attention of a single head: q (head_size,) against keys and values (pos + 1, head_size)
static void attention_head(float* xb, const float* q, const float* keys, const float* values,
                           float* att, int pos, int head_size) {
    int t;
    int i;
    float scale = 1.0f / sqrtf((float)head_size);
    // attention scores for all timesteps, including the current one
    for (t = 0; t <= pos; t++) {
        const float* k = keys + t * head_size;
        float score = 0.0f;
        for (i = 0; i < head_size; i++) {
            score += q[i] * k[i];
        }
        att[t] = score * scale;
    }
    // softmax the scores to get attention weights, from 0..pos inclusively
    softmax(att, pos + 1, 1);
    // weighted sum of the values
    for (i = 0; i < head_size; i++) {
        xb[i] = 0.0f;
    }
    for (t = 0; t <= pos; t++) {
        const float* v = values + t * head_size;
        float a = att[t];
        for (i = 0; i < head_size; i++) {
            xb[i] += a * v[i];
        }
    }
}

// SwiGLU non-linearity: hb = silu(hb) * hb2, with silu(x) = x * sigmoid(x)
static void swiglu(float* hb, const float* hb2, float* tmp, int size) {
    int i;
    for (i = 0; i < size; i++) {
        tmp[i] = -hb[i];
    }
    for (i = 0; i < size; i++) {
        tmp[i] = expf(tmp[i]);
    }
    for (i = 0; i < size; i++) {
        hb[i] = hb[i] * (1.0f / (1.0f + tmp[i])) * hb2[i];
    }
}

// the parallel sections of forward()
typedef struct {
    Transformer* t;
    int pos;
    int head_size;
    // of the current layer:
    Matrix* m;
    float* keys;
    float* values;
} Forward;

static void qkv_task(void* arg, int thread) {
    Forward* f = arg;
    RunState* s = &f->t->state;
    matmul_part(f->m + WQ, s->q, s->xb, thread);
    matmul_part(f->m + WK, s->k, s->xb, thread);
    matmul_part(f->m + WV, s->v, s->xb, thread);
}

static int attention_threads(const Forward* f) {
    const Config* p = &f->t->config;
    return limit_threads(p->n_heads, 2.0 * p->dim * (f->pos + 1));
}

static void attention_task(void* arg, int thread) {
    Forward* f = arg;
    Config* p = &f->t->config;
    RunState* s = &f->t->state;
    int kv_mul = p->n_heads / p->n_kv_heads;  // integer multiplier of the kv sharing in multiquery
    int threads = attention_threads(f);
    int last = p->n_heads * (thread + 1) / threads;
    int h;
    for (h = p->n_heads * thread / threads; h < last; h++) {
        size_t cache = (size_t)(h / kv_mul) * p->seq_len * f->head_size;
        attention_head(s->xb + h * f->head_size, s->q + h * f->head_size, f->keys + cache, f->values + cache,
                       s->att + h * p->seq_len, f->pos, f->head_size);
    }
}

static void wo_task(void* arg, int thread) {
    Forward* f = arg;
    matmul_part(f->m + WO, f->t->state.xb2, f->t->state.xb, thread);
}

static void ffn_task(void* arg, int thread) {
    Forward* f = arg;
    RunState* s = &f->t->state;
    Matrix* w1 = f->m + W1;
    int threads = matrix_threads(w1);
    int first = first_panel(w1, thread, threads) * PANEL;
    int last = first_panel(w1, thread + 1, threads) * PANEL;
    if (last > w1->rows) last = w1->rows;
    matmul_part(w1, s->hb, s->xb, thread);
    matmul_part(f->m + W3, s->hb2, s->xb, thread);
    swiglu(s->hb + first, s->hb2 + first, s->hb3 + first, last - first);
}

static void w2_task(void* arg, int thread) {
    Forward* f = arg;
    matmul_part(f->m + W2, f->t->state.xb, f->t->state.hb, thread);
}

static void classifier_task(void* arg, int thread) {
    Forward* f = arg;
    matmul_part(f->t->weights.wcls, f->t->state.logits, f->t->state.x, thread);
}

float* forward(Transformer* transformer, int token, int pos, int need_logits) {
    int l;
    int i;
    int h;
    Forward f;

    // a few convenience variables
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    float* x = s->x;

    int dim = p->dim;
    int head_size = dim / p->n_heads;
    size_t head_cache = (size_t)p->seq_len * head_size;
    // copy the token embedding into x
    load_weights(x, w->token_embedding_table + (size_t)token * dim, dim);

    // the RoPE rotation only depends on the position, so it is the same for all layers and heads
    for (i = 0; i < head_size / 2; i++) {
        s->fcr[i] = cosf(pos * s->freq[i]);
        s->fci[i] = sinf(pos * s->freq[i]);
    }

    f.t = transformer;
    f.pos = pos;
    f.head_size = head_size;

    // forward all the layers
    for (l = 0; l < p->n_layers; l++) {
        f.m = w->matrices + l * LAYER_MATRICES;
        f.keys = s->key_cache + l * p->n_kv_heads * head_cache;
        f.values = s->value_cache + l * p->n_kv_heads * head_cache;

        // attention rmsnorm
        rmsnorm(s->xb, x, w->rms_att_weight + l * dim, dim);

        // qkv matmuls for this position
        run_parallel(qkv_task, &f, matrix_threads(f.m + WQ));

        rotate(s->q, p->n_heads, head_size, s->fcr, s->fci);
        rotate(s->k, p->n_kv_heads, head_size, s->fcr, s->fci);

        // append key and value to the cache of each head
        for (h = 0; h < p->n_kv_heads; h++) {
            size_t at = h * head_cache + pos * head_size;
            memcpy(f.keys + at, s->k + h * head_size, head_size * sizeof(float));
            memcpy(f.values + at, s->v + h * head_size, head_size * sizeof(float));
        }

        // multihead attention, the heads are independent
        run_parallel(attention_task, &f, attention_threads(&f));

        // final matmul to get the output of the attention
        run_parallel(wo_task, &f, matrix_threads(f.m + WO));

        // residual connection back into x
        for (i = 0; i < dim; i++) {
            x[i] += s->xb2[i];
        }

        // ffn rmsnorm
        rmsnorm(s->xb, x, w->rms_ffn_weight + l * dim, dim);

        // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
        // first calculate everything in the parentheses
        run_parallel(ffn_task, &f, matrix_threads(f.m + W1));

        // final matmul to get the output of the ffn
        run_parallel(w2_task, &f, matrix_threads(f.m + W2));

        // residual connection
        for (i = 0; i < dim; i++) {
            x[i] += s->xb[i];
        }
    }

    if (!need_logits) {
        return NULL;
    }

    // final rmsnorm
    rmsnorm(x, x, w->rms_final_weight, dim);

    // classifier into logits
    run_parallel(classifier_task, &f, matrix_threads(w->wcls));
    return s->logits;
}

// ----------------------------------------------------------------------------
// The Byte Pair Encoding (BPE) Tokenizer that translates strings <-> tokens

typedef struct {
    char* str;
    int id;
} TokenIndex;

typedef struct {
    char** vocab;
    float* vocab_scores;
    TokenIndex* sorted_vocab;
    int vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[512];  // stores all single-byte strings
} Tokenizer;

int compare_tokens(const void* a, const void* b) {
    return strcmp(((TokenIndex*)a)->str, ((TokenIndex*)b)->str);
}

void build_tokenizer(Tokenizer* t, char* tokenizer_path, int vocab_size) {
    int i;
    int len;
    unsigned int score_bits;
    FILE* file;

    // i should have written the vocab_size into the tokenizer file... sigh
    t->vocab_size = vocab_size;
    // malloc space to hold the scores and the strings
    t->vocab = (char**)malloc(vocab_size * sizeof(char*));
    t->vocab_scores = (float*)malloc(vocab_size * sizeof(float));
    t->sorted_vocab = NULL;  // initialized lazily
    for (i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }
    // read in the file
    // fprintf(stdout, "Loading tokenizer: %s\n", tokenizer_path);
    file = fopen(tokenizer_path, "rb");
    if (!file) {
        fprintf(stderr, "couldn't load %s\n", tokenizer_path);
        exit(EXIT_FAILURE);
    }
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) {
        fprintf(stderr, "tokenizer: failed read (A)\n");
        exit(EXIT_FAILURE);
    }

    t->max_token_length = le_int(t->max_token_length);

    for (i = 0; i < vocab_size; i++) {
        if (fread(&score_bits, sizeof(score_bits), 1, file) != 1) {
            fprintf(stderr, "tokenizer: failed read (B)\n");
            exit(EXIT_FAILURE);
        }
        t->vocab_scores[i] = le_float(score_bits);
        if (fread(&len, sizeof(int), 1, file) != 1) {
            fprintf(stderr, "tokenizer: failed read (C)\n");
            exit(EXIT_FAILURE);
        }
        len = le_int(len);
        t->vocab[i] = (char*)malloc(len + 1);
        if (fread(t->vocab[i], len, 1, file) != 1) {
            fprintf(stderr, "tokenizer: failed read (D)\n");
            exit(EXIT_FAILURE);
        }
        t->vocab[i][len] = '\0';  // add the string terminating token
    }
    fclose(file);
}

void free_tokenizer(Tokenizer* t) {
    int i;
    for (i = 0; i < t->vocab_size; i++) {
        free(t->vocab[i]);
    }
    free(t->vocab);
    free(t->vocab_scores);
    free(t->sorted_vocab);
}

char* decode(Tokenizer* t, int prev_token, int token) {
    unsigned char byte_val;
    char* piece = t->vocab[token];
    // following BOS (1) token, sentencepiece decoder strips any leading whitespace (see PR #89)
    if (prev_token == 1 && piece[0] == ' ') {
        piece++;
    }
    // careful, some tokens designate raw bytes, and look like e.g. '<0x01>'
    // parse this and convert and return the actual byte

    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        piece = (char*)t->byte_pieces + byte_val * 2;
    }
    return piece;
}

void safe_printf(char* piece) {
    // piece might be a raw byte token, and we only want to print printable chars or whitespace
    // because some of the other bytes can be various control codes, backspace, etc.
    if (piece == NULL) {
        return;
    }
    if (piece[0] == '\0') {
        return;
    }
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) {
            return;  // bad byte, don't print it
        }
    }
    printf("%s", piece);
}

int str_lookup(char* str, TokenIndex* sorted_vocab, int vocab_size) {
    // efficiently find the perfect match for str in vocab, return its index or -1 if not found
    TokenIndex* res;
    TokenIndex tok;  // acts as the key to search for
    tok.str = str;
    res = bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

void encode(Tokenizer* t, char* text, int8_t bos, int8_t eos, int* tokens, int* n_tokens) {
    float best_score = -1e10;
    int best_id = -1;
    int best_idx = -1;
    int i;
    int id;
    char* str_buffer;
    int dummy_prefix;
    char* c;
    size_t str_len;
    // encode the string text (input) into an upper-bound preallocated tokens[] array
    // bos != 0 means prepend the BOS token (=1), eos != 0 means append the EOS token (=2)
    if (text == NULL) {
        fprintf(stderr, "cannot encode NULL text\n");
        exit(EXIT_FAILURE);
    }

    if (t->sorted_vocab == NULL) {
        // lazily malloc and sort the vocabulary
        t->sorted_vocab = malloc(t->vocab_size * sizeof(TokenIndex));
        for (i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id = i;
        }
        qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }

    // create a temporary buffer that will store merge candidates of always two consecutive tokens
    // *2 for concat, +1 for null terminator +2 for UTF8 (in case max_token_length is 1)
    str_buffer = malloc((t->max_token_length * 2 + 1 + 2) * sizeof(char));
    str_len = 0;

    // start at 0 tokens
    *n_tokens = 0;

    // add optional BOS (=1) token, if desired
    if (bos) tokens[(*n_tokens)++] = 1;

    // add_dummy_prefix is true by default
    // so prepend a dummy prefix token to the input string, but only if text != ""
    // TODO: pretty sure this isn't correct in the general case but I don't have the
    // energy to read more of the sentencepiece code to figure out what it's doing
    if (text[0] != '\0') {
        dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        tokens[(*n_tokens)++] = dummy_prefix;
    }

    // Okay UTF-8 time. This will get messy. Here is the reference from Wikipedia:
    // Code point ↔ UTF-8 conversion
    // First code point	Last code point	Byte 1	Byte 2	Byte 3	Byte 4
    // U+0000	U+007F	    0xxxxxxx
    // U+0080	U+07FF	    110xxxxx	10xxxxxx
    // U+0800	U+FFFF	    1110xxxx	10xxxxxx	10xxxxxx
    // U+10000	U+10FFFF    11110xxx	10xxxxxx	10xxxxxx	10xxxxxx

    // process the raw (UTF-8) byte sequence of the input string
    for (c = text; *c != '\0'; c++) {
        // reset buffer if the current byte is ASCII or a leading byte
        // 0xC0 is 11000000, so (*c & 0xC0) keeps the first 2 bits and zeros the rest
        // 0x80 is 10000000
        // in UTF-8, all continuation bytes start with "10" in first two bits
        // so in English this is: "if this byte is not a continuation byte"
        if ((*c & 0xC0) != 0x80) {
            // this byte must be either a leading byte (11...) or an ASCII char (0x...)
            // => reset our location, as we're starting a new UTF-8 codepoint
            str_len = 0;
        }

        // append the current byte to the buffer
        str_buffer[str_len++] = *c;  // ++ is post-increment, incremented after this line
        str_buffer[str_len] = '\0';

        // while the next character is a continuation byte, continue appending
        // but if there are too many of them, just stop to avoid overruning str_buffer size.
        if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }

        // ok c+1 is not a continuation byte, so we've read in a full codepoint
        id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);

        if (id != -1) {
            // we found this codepoint in vocab, add it as a token
            tokens[(*n_tokens)++] = id;
        } else {
            // byte_fallback encoding: just encode each byte as a token
            // +3 is here because the first 3 vocab elements are <unk>, <s>, </s>
            // so the individual bytes only start at index 3
            for (i = 0; i < str_len; i++) {
                tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
            }
        }
        str_len = 0;  // protect against a sequence of stray UTF8 continuation bytes
    }

    // merge the best consecutive pair each iteration, according the scores in vocab_scores
    while (1) {
        best_score = -1e10;
        best_id = -1;
        best_idx = -1;

        for (i = 0; i < (*n_tokens - 1); i++) {
            // check if we can merge the pair (tokens[i], tokens[i+1])
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                // this merge pair exists in vocab! record its score and position
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }

        if (best_idx == -1) {
            break;  // we couldn't find any more pairs to merge, so we're done
        }

        // merge the consecutive pair (best_idx, best_idx+1) into new token best_id
        tokens[best_idx] = best_id;
        // delete token at position best_idx+1, shift the entire sequence back 1
        for (i = best_idx + 1; i < (*n_tokens - 1); i++) {
            tokens[i] = tokens[i + 1];
        }
        (*n_tokens)--;  // token length decreased
    }

    // add optional EOS (=2) token, if desired
    if (eos) tokens[(*n_tokens)++] = 2;

    free(str_buffer);
}

// ----------------------------------------------------------------------------
// The Sampler, which takes logits and returns a sampled token
// sampling can be done in a few ways: greedy argmax, sampling, top-p sampling

typedef struct {
    float prob;
    int index;
} ProbIndex;  // struct used when sorting probabilities during top-p sampling

typedef struct {
    int vocab_size;
    ProbIndex* probindex;  // buffer used in top-p sampling
    float temperature;
    float topp;
    unsigned long long rng_state;
} Sampler;

int sample_argmax(float* probabilities, int n) {
    // return the index that has the highest probability
    int i;
    int max_i = 0;
    float max_p = probabilities[0];
    for (i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

int sample_mult(float* probabilities, int n, float coin) {
    // sample index from probabilities (they must sum to 1!)
    // coin is a random number in [0, 1), usually from random_f32()
    int i;
    float cdf = 0.0f;
    for (i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf) {
            return i;
        }
    }
    return n - 1;  // in case of rounding errors
}

int compare(const void* a, const void* b) {
    ProbIndex* a_ = (ProbIndex*)a;
    ProbIndex* b_ = (ProbIndex*)b;
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

int sample_topp(float* probabilities, int n, float topp, ProbIndex* probindex, float coin) {
    // top-p sampling (or "nucleus sampling") samples from the smallest set of
    // tokens that exceed probability topp. This way we never sample tokens that
    // have very low probabilities and are less likely to go "off the rails".
    // coin is a random number in [0, 1), usually from random_f32()
    float cdf;
    float r;
    int i;
    float cumulative_prob;
    int last_idx;
    int n0 = 0;
    // quicksort indices in descending order of probabilities
    // values smaller than (1 - topp) / (n - 1) cannot be part of the result
    // so for efficiency we crop these out as candidates before sorting
    const float cutoff = (1.0f - topp) / (n - 1);
    for (i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;
            probindex[n0].prob = probabilities[i];
            n0++;
        }
    }
    qsort(probindex, n0, sizeof(ProbIndex), compare);

    // truncate the list where cumulative probability exceeds topp
    cumulative_prob = 0.0f;
    last_idx = n0 - 1;  // in case of rounding errors consider all elements
    for (i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) {
            last_idx = i;
            break;  // we've exceeded topp by including last_idx
        }
    }

    // sample from the truncated list
    r = coin * cumulative_prob;
    cdf = 0.0f;

    for (i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) {
            return probindex[i].index;
        }
    }
    return probindex[last_idx].index;  // in case of rounding errors
}

void build_sampler(Sampler* sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed) {
    sampler->vocab_size = vocab_size;
    sampler->temperature = temperature;
    sampler->topp = topp;
    sampler->rng_state = rng_seed;
    // buffer only used with nucleus sampling; may not need but it's ~small
    sampler->probindex = malloc(sampler->vocab_size * sizeof(ProbIndex));
}

void free_sampler(Sampler* sampler) {
    free(sampler->probindex);
}

unsigned int random_u32(unsigned long long* state) {
    // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
float random_f32(unsigned long long* state) {  // random float32 in [0,1)
    return (random_u32(state) >> 8) / 16777216.0f;
}

int sample(Sampler* sampler, float* logits) {
    // sample the token given the logits and some hyperparameters
    int next;
    float coin;
    int q;
    if (sampler->temperature == 0.0f) {
        // greedy argmax sampling: take the token with the highest probability
        next = sample_argmax(logits, sampler->vocab_size);
    } else {
        // apply the temperature to the logits
        if (sampler->temperature != 1.0f) {
            float scale = 1.0f / sampler->temperature;
            for (q = 0; q < sampler->vocab_size; q++) {
                logits[q] *= scale;
            }
        }
        // apply softmax to the logits to get the probabilities for next token
        softmax(logits, sampler->vocab_size, limit_threads(sampler->vocab_size / 256, 32.0 * sampler->vocab_size));
        // flip a (float) coin (this is our source of entropy for sampling)
        coin = random_f32(&sampler->rng_state);
        // we sample from this distribution to get the next token
        if (sampler->topp <= 0 || sampler->topp >= 1) {
            // simply sample from the predicted probability distribution
            next = sample_mult(logits, sampler->vocab_size, coin);
        } else {
            // top-p (nucleus) sampling, clamping the least likely tokens to zero
            next = sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
        }
    }
    return next;
}

// ----------------------------------------------------------------------------
// utilities: time

double time_in_ms(void) {
    // return time in milliseconds, for benchmarking the model speed
    struct timespec time;
    clock_gettime(CLOCK_REALTIME, &time);
    return time.tv_sec * 1000.0 + time.tv_nsec / 1000000.0;  // double: long is 32 bit on n32
}

// ----------------------------------------------------------------------------
// generation loop

void generate(Transformer* transformer, Tokenizer* tokenizer, Sampler* sampler, char* prompt, int steps) {
    int token;
    int pos;
    double start;
    int next;
    int* prompt_tokens;
    char* piece;
    float* logits;
    char* empty_prompt = "";
    int num_prompt_tokens = 0;
    if (prompt == NULL) {
        prompt = empty_prompt;
    }

    // encode the (string) prompt into tokens sequence

    prompt_tokens = (int*)malloc((strlen(prompt) + 3) * sizeof(int));  // +3 for '\0', ?BOS, ?EOS
    encode(tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
    if (num_prompt_tokens < 1) {
        fprintf(stderr, "something is wrong, expected at least 1 prompt token\n");
        exit(EXIT_FAILURE);
    }

    // start the main loop
    start = 0;                 // used to time our code, only initialized after first iteration
    token = prompt_tokens[0];  // kick off with the first token in the prompt
    pos = 0;                   // position in the sequence

    while (pos < steps) {
        // forward the transformer to get logits for the next token
        logits = forward(transformer, token, pos, pos >= num_prompt_tokens - 1);
        // advance the state machine
        if (pos < num_prompt_tokens - 1) {
            // if we are still processing the input prompt, force the next prompt token
            next = prompt_tokens[pos + 1];
        } else {
            // otherwise sample the next token from the logits
            next = sample(sampler, logits);
        }
        pos++;

        // data-dependent terminating condition: the BOS (=1) token delimits sequences
        if (next == 1) {
            break;
        }

        // print the token as string, decode it with the Tokenizer object
        piece = decode(tokenizer, token, next);
        if (silent != 1) safe_printf(piece);  // same as printf("%s", piece), but skips "unsafe" bytes
        fflush(stdout);
        token = next;

        // init the timer here because the first iteration can be slower
        if (start == 0) {
            start = time_in_ms();
        }
    }
    printf("\n");

    // report achieved tok/s (pos-1 because the timer starts after first iteration)
    if (pos > 1) {
        double end = time_in_ms();
        g_toks = (pos - 1) / (end - start) * 1000;
        fprintf(stderr, "achieved tok/s: %f\n", g_toks);
    }

    free(prompt_tokens);
}

void read_stdin(const char* guide, char* buffer, size_t bufsize) {
    // read a line from stdin, up to but not including \n
    printf("%s", guide);
    if (fgets(buffer, bufsize, stdin) != NULL) {
        size_t len = strlen(buffer);
        if (len > 0 && buffer[len - 1] == '\n') {
            buffer[len - 1] = '\0';  // strip newline
        }
    }
}

// ----------------------------------------------------------------------------
// chat loop
// I manually inspected the tokens for a few chat conversations compared to
// python reference and that seemed ok, but this was not thoroughly tested and
// is not safely implemented, it's more a proof of concept atm.

void chat(Transformer* transformer, Tokenizer* tokenizer, Sampler* sampler,
          char* cli_user_prompt, char* cli_system_prompt, int steps) {
    // buffers for reading the system prompt and user prompt from stdin
    // you'll notice they are soomewhat haphazardly and unsafely set atm
    char system_prompt[512];
    char user_prompt[512];
    char rendered_prompt[1152];
    int num_prompt_tokens = 0;
    int* prompt_tokens = (int*)malloc(1152 * sizeof(int));
    int user_idx = 0;
    float* logits;
    char* piece;
    // start the main loop
    int8_t user_turn = 1;  // user starts
    int next = 0;          // will store the next token in the sequence
    int token;             // stores the current token to feed into the transformer
    int pos = 0;           // position in the sequence
    while (pos < steps) {
        // when it is the user's turn to contribute tokens to the dialog...
        if (user_turn) {
            // get the (optional) system prompt at position 0
            if (pos == 0) {
                // at position 0, the user can also contribute a system prompt
                if (cli_system_prompt == NULL) {
                    // system prompt was not passed in, attempt to get it from stdin
                    read_stdin("Enter system prompt (optional): ", system_prompt, sizeof(system_prompt));
                } else {
                    // system prompt was passed in, use it
                    strcpy(system_prompt, cli_system_prompt);
                }
            }
            // get the user prompt
            if (pos == 0 && cli_user_prompt != NULL) {
                // user prompt for position 0 was passed in, use it
                strcpy(user_prompt, cli_user_prompt);
            } else {
                // otherwise get user prompt from stdin
                read_stdin("User: ", user_prompt, sizeof(user_prompt));
            }
            // render user/system prompts into the Llama 2 Chat schema
            if (pos == 0 && system_prompt[0] != '\0') {
                char system_template[] = "[INST] <<SYS>>\n%s\n<</SYS>>\n\n%s [/INST]";
                sprintf(rendered_prompt, system_template, system_prompt, user_prompt);
            } else {
                char user_template[] = "[INST] %s [/INST]";
                sprintf(rendered_prompt, user_template, user_prompt);
            }
            // encode the rendered prompt into tokens
            encode(tokenizer, rendered_prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
            user_idx = 0;  // reset the user index
            user_turn = 0;
            printf("Assistant: ");
        }

        // determine the token to pass into the transformer next
        if (user_idx < num_prompt_tokens) {
            // if we are still processing the input prompt, force the next prompt token
            token = prompt_tokens[user_idx++];
        } else {
            // otherwise use the next token sampled from previous turn
            token = next;
        }
        // EOS (=2) token ends the Assistant turn
        if (token == 2) {
            user_turn = 1;
        }

        // forward the transformer to get logits for the next token
        logits = forward(transformer, token, pos, user_idx >= num_prompt_tokens);
        pos++;
        if (user_idx < num_prompt_tokens) {
            continue;  // still processing the prompt, there is nothing to sample
        }
        next = sample(sampler, logits);

        if (next != 2) {
            // the Assistant is responding, so print its output
            piece = decode(tokenizer, token, next);
            safe_printf(piece);  // same as printf("%s", piece), but skips "unsafe" bytes
            fflush(stdout);
        }
        if (next == 2) {
            printf("\n");
        }
    }
    printf("\n");
    free(prompt_tokens);
}

// ----------------------------------------------------------------------------
// CLI, include only if not testing
#ifndef TESTING

void error_usage() {
    fprintf(stderr, "Version: 20261210\n");
    fprintf(stderr, "Usage:   run <checkpoint> [options]\n");
    fprintf(stderr, "Example: run model.bin -n 256 -i \"Once upon a time\"\n");
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  -t <float>  temperature in [0,inf], default 1.0\n");
    fprintf(stderr, "  -p <float>  p value in top-p (nucleus) sampling in [0,1] default 0.9\n");
    fprintf(stderr, "  -s <int>    random seed, default time(NULL)\n");
    fprintf(stderr, "  -n <int>    number of steps to run for, default 256. 0 = max_seq_len\n");
    fprintf(stderr, "  -i <string> input prompt\n");
    fprintf(stderr, "  -z <string> optional path to custom tokenizer\n");
    fprintf(stderr, "  -m <string> mode: generate|chat|benchmark, default: generate\n");
    fprintf(stderr, "  -y <string> (optional) system prompt in chat mode\n");
    fprintf(stderr, "  -c <int> number of threads, default 0 = one per online CPU\n");
    exit(EXIT_FAILURE);
}

static int run_main(int argc, char* argv[]) {
    // default parameters
    char* checkpoint_path = NULL;  // e.g. out/model.bin
    char* tokenizer_path = "tokenizer.bin";
    float temperature = 1.0f;         // 0.0 = greedy deterministic. 1.0 = original. don't set higher
    float topp = 0.9f;                // top-p in nucleus sampling. 1.0 = off. 0.9 works well, but slower
    int steps = 256;                  // number of steps to run for
    char* prompt = NULL;              // prompt string
    unsigned long long rng_seed = 0;  // seed rng with time by default
    char* mode = "generate";          // generate|chat
    char* system_prompt = NULL;       // the (optional) system prompt to use in chat mode
    Tokenizer tokenizer;
    Sampler sampler;
    Transformer transformer;
    int bestCount;  // track max. thread count
    double bestToks;
    double last_toks;
    int b;
    int maxThreadCount;
    int i;
    // poor man's C argparse so we can override the defaults above from the command line
    if (argc >= 2) {
        checkpoint_path = argv[1];
    } else {
        error_usage();
    }
    for (i = 2; i < argc; i += 2) {
        // do some basic validation
        if (i + 1 >= argc) {
            error_usage();
        }  // must have arg after flag
        if (argv[i][0] != '-') {
            error_usage();
        }  // must start with dash
        if (strlen(argv[i]) != 2) {
            error_usage();
        }  // must be -x (one dash, one letter)
        // read in the args
        if (argv[i][1] == 't') {
            temperature = atof(argv[i + 1]);
        } else if (argv[i][1] == 'p') {
            topp = atof(argv[i + 1]);
        } else if (argv[i][1] == 's') {
            rng_seed = atoi(argv[i + 1]);
        } else if (argv[i][1] == 'n') {
            steps = atoi(argv[i + 1]);
        } else if (argv[i][1] == 'i') {
            prompt = argv[i + 1];
        } else if (argv[i][1] == 'z') {
            tokenizer_path = argv[i + 1];
        } else if (argv[i][1] == 'm') {
            mode = argv[i + 1];
        } else if (argv[i][1] == 'y') {
            system_prompt = argv[i + 1];
        } else if (argv[i][1] == 'c') {
            CPU_COUNT = atoi(argv[i + 1]);
        } else {
            error_usage();
        }
    }

    // parameter validation/overrides
    if (rng_seed <= 0) rng_seed = (unsigned int)time(NULL);
    if (temperature < 0.0) temperature = 0.0;
    if (topp < 0.0 || 1.0 < topp) topp = 0.9;
    if (steps < 0) steps = 0;

    if (CPU_COUNT < 0) CPU_COUNT = 1;
    if (CPU_COUNT == 0) CPU_COUNT = online_cpus();
    if (CPU_COUNT > MAX_THREADS) CPU_COUNT = MAX_THREADS;
    if (strcmp(mode, "benchmark") == 0) temperature = 0.0f;  // same work in every run

    start_pool(strcmp(mode, "benchmark") == 0 ? 1 : CPU_COUNT);

    // build the Transformer via the model .bin file
    build_transformer(&transformer, checkpoint_path);
    if (steps == 0 || steps > transformer.config.seq_len) steps = transformer.config.seq_len;  // ovrerride to ~max length

    // build the Tokenizer via the tokenizer .bin file
    build_tokenizer(&tokenizer, tokenizer_path, transformer.config.vocab_size);

    // build the Sampler
    build_sampler(&sampler, transformer.config.vocab_size, temperature, topp, rng_seed);

    // run!
    if (strcmp(mode, "generate") == 0) {
        generate(&transformer, &tokenizer, &sampler, prompt, steps);
    } else if (strcmp(mode, "chat") == 0) {
        chat(&transformer, &tokenizer, &sampler, prompt, system_prompt, steps);
    } else if (strcmp(mode, "benchmark") == 0) {
        bestCount = 1;  // track max. thread count
        bestToks = 0.0;
        last_toks = 0;
        maxThreadCount = CPU_COUNT;
        printf("Benchmark mode: Testing for best thread count (1 to %i)\n", maxThreadCount);
        printf("(Use -c option to override max. thread count)\n");
        if (steps == 256) steps = 20;  // number of words to generate
        silent = 1;                    // suppress text output

        for (b = 1; b <= maxThreadCount; b++) {
            stop_pool();
            start_pool(b);
            pack_weights(&transformer);
            printf("---\nThreads: %i\n", b);
            generate(&transformer, &tokenizer, &sampler, prompt, steps);
            if (g_toks > last_toks) {
                bestToks = g_toks;
                bestCount = b;
                last_toks = g_toks;
            }
        }
        printf("\n\n-- Benchmark completed --\nBest value: -c %i (%f token/second)\n", bestCount, bestToks);
    } else {
        fprintf(stderr, "unknown mode: %s\n", mode);
        error_usage();
    }

    // memory and file handles cleanup
    free_sampler(&sampler);
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);
    stop_pool();
    return 0;
}

typedef struct {
    int argc;
    char** argv;
    int result;
} MainArgs;

static void* main_thread(void* arg) {
    MainArgs* a = arg;
    a->result = run_main(a->argc, a->argv);
    return NULL;
}

int main(int argc, char* argv[]) {
    // the initial thread cannot be pinned on IRIX, so do everything in a bound one
    pthread_t thread;
    MainArgs args;
    args.argc = argc;
    args.argv = argv;
    args.result = EXIT_FAILURE;
    create_thread(&thread, main_thread, &args);
    pthread_join(thread, NULL);
    return args.result;
}
#endif

#ifndef MNG_H
#define MNG_H

#include "ai_rng.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef MNG_DEF
#define MNG_DEF
#endif

#define MG_DTYPE double
typedef MG_DTYPE mg_dtype;
typedef float (*MgRndFn)(float min, float max, void *ctx);

typedef enum { MNG_ACT_NONE, MNG_ACT_TANH, MNG_ACT_RELU, MNG_ACT_SIGMOID, MNG_ACT_SOFTMAX } MngAct;

typedef struct {
    mg_dtype data;                  // data in Value
    float grad;                     // gradiant of this Value
    size_t prev0, prev1;            // indexes of the childs of this Value
    float local_grad0, local_grad1; // gradiant of prev0,prev1
} Value;

typedef struct {
    Value *values;      // an array of values
    size_t capacity;    // current capacity of the Tape
    size_t size;        // current size of the Tape
    size_t param_count; // the end of paramaters(w,b) , from index 1 to param_count)
} Tape;

typedef struct {
    size_t *w, b;   // indecies of weights and the bias
    size_t in_size; // how many inputs this neuron recive
} Neuron;

typedef struct {
    Neuron *neurons; // an array of neurons of size (out_size)
    size_t in_size;  // how many inputs this layer recive
    size_t out_size; // how many outputs this layer gives(or number of neurons in this layer)
    MngAct act;      // Activation kind
    size_t *scratch;
} Layer;

typedef struct {
    Layer *layers;
    size_t num_layers;
    size_t *buf_a, *buf_b;
} Mlp;

typedef struct {
    size_t in_size;
    size_t *layer_sizes;
    MngAct *acts; // if NULL it defaults to MNG_ACT_TANH to all layers
    size_t num_layers;
    MgRndFn rnd_fn;
    void *ctx;
    uint64_t seed;
} MlpConfig;

MNG_DEF size_t tape_push(Tape *t, Value v);
MNG_DEF void tape_init(Tape *t, size_t capacity);
MNG_DEF void tape_free(Tape *t);
static inline void tape_reset(Tape *t);
static inline size_t tape_val(Tape *t, mg_dtype data);
static inline size_t val_add(Tape *t, size_t i_1, size_t i_2);
static inline size_t val_sub(Tape *t, size_t i_1, size_t i_2);
static inline size_t val_mul(Tape *t, size_t i_1, size_t i_2);
static inline size_t val_div(Tape *t, size_t i_1, size_t i_2);
static inline size_t val_pow(Tape *t, size_t i_1, mg_dtype exp);
static inline size_t val_exp(Tape *t, size_t i_1);
static inline size_t val_tanh(Tape *t, size_t i_1);
static inline size_t val_sigmoid(Tape *t, size_t i_1);
static inline size_t val_relu(Tape *t, size_t i_1);
static inline void print_value(const Tape *t, size_t idx);
MNG_DEF void val_backward(const Tape *t, size_t root_i);

MNG_DEF bool mng_neuron_init(Tape *t, Neuron *n, MgRndFn rnd_fn, void *ctx, size_t in_size);
MNG_DEF bool mng_layer_init(Tape *t, Layer *layer, MgRndFn rnd_fn, void *ctx, size_t in_size,
                            size_t out_size, MngAct act);
MNG_DEF bool mng_mlp_init(Tape *t, Mlp *mlp, const MlpConfig *config);
MNG_DEF void mng_free_mlp(Mlp *mlp);
static inline size_t mng_neuron_forward(Tape *t, const Neuron *neuron, const size_t *in,
                                        MngAct act);
static inline void mng_layer_forward(Tape *t, const Layer *layer, const size_t *in, size_t *out);
static inline void mng_mlp_forward(Tape *t, const Mlp *mlp, const size_t *in, size_t *out);

#ifdef MNG_IMPLEMENTATION
#define AIRNG_IMPLEMENTATION
#include "ai_rng.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

MNG_DEF size_t tape_push(Tape *t, Value v) {
    if (!t)
        return 0;
    if (t->size >= t->capacity) {
        if (t->capacity > SIZE_MAX / 2 / sizeof(*t->values)) // overflow
            return 0;
        size_t new_cap = t->capacity * 2;
        Value *tmp = realloc(t->values, new_cap * sizeof(*t->values));
        if (!tmp)
            return 0;
        t->values = tmp;
        t->capacity = new_cap;
    }
    t->values[t->size++] = v;
    return t->size - 1;
}

MNG_DEF void tape_init(Tape *t, size_t capacity) {
    if (!t)
        return;
    *t = (Tape){0};
    if (capacity > SIZE_MAX / sizeof(*t->values)) // overflow
        return;
    capacity = capacity > 0 ? capacity : 4;
    t->values = malloc(capacity * sizeof(*t->values));
    if (!t->values)
        return;
    t->capacity = capacity;
    t->param_count = 1;
    (void)tape_push(t, (Value){0}); // a dummy value at index 0
}

MNG_DEF void tape_free(Tape *t) {
    if (!t)
        return;
    free(t->values);
    *t = (Tape){0};
}

static inline void tape_reset(Tape *t) {
    if (!t)
        return;
    t->size = t->param_count;
}

static inline size_t tape_val(Tape *t, mg_dtype data) {
    return tape_push(t, (Value){.data = data});
}

static inline size_t val_add(Tape *t, size_t i_1, size_t i_2) {
    if (!t || !t->values)
        return 0;
    mg_dtype d1 = t->values[i_1].data;
    mg_dtype d2 = t->values[i_2].data;
    return tape_push(
        t,
        (Value){
            .data = d1 + d2, .prev0 = i_1, .prev1 = i_2, .local_grad0 = 1.0, .local_grad1 = 1.0});
}

static inline size_t val_sub(Tape *t, size_t i_1, size_t i_2) {
    if (!t || !t->values)
        return 0;
    mg_dtype d1 = t->values[i_1].data;
    mg_dtype d2 = t->values[i_2].data;
    return tape_push(
        t,
        (Value){
            .data = d1 - d2, .prev0 = i_1, .prev1 = i_2, .local_grad0 = 1.0, .local_grad1 = -1.0});
}

static inline size_t val_mul(Tape *t, size_t i_1, size_t i_2) {
    if (!t || !t->values)
        return 0;
    mg_dtype d1 = t->values[i_1].data;
    mg_dtype d2 = t->values[i_2].data;
    return tape_push(
        t,
        (Value){.data = d1 * d2, .prev0 = i_1, .prev1 = i_2, .local_grad0 = d2, .local_grad1 = d1});
}

static inline size_t val_div(Tape *t, size_t i_1, size_t i_2) {
    if (!t || !t->values)
        return 0;
    mg_dtype d1 = t->values[i_1].data;
    mg_dtype d2 = t->values[i_2].data;
    if (d2 == 0)
        return 0;
    return tape_push(t, (Value){.data = d1 / d2,
                                .prev0 = i_1,
                                .prev1 = i_2,
                                .local_grad0 = 1.0 / d2,
                                .local_grad1 = -d1 / (d2 * d2)});
}

static inline size_t val_pow(Tape *t, size_t i_1, mg_dtype exp) {
    if (!t || !t->values)
        return 0;
    mg_dtype d1 = t->values[i_1].data;
    mg_dtype p = (sizeof(mg_dtype) == sizeof(double)) ? pow(d1, exp) : powf(d1, exp);
    mg_dtype p1 = (sizeof(mg_dtype) == sizeof(double)) ? pow(d1, exp - 1) : powf(d1, exp - 1);
    return tape_push(t,
                     (Value){.data = p, .prev0 = i_1, .local_grad0 = exp * p1, .local_grad1 = 0});
}

static inline size_t val_exp(Tape *t, size_t i_1) {
    if (!t || !t->values)
        return 0;
    mg_dtype d1 = t->values[i_1].data;
    mg_dtype e = (sizeof(mg_dtype) == sizeof(double)) ? exp(d1) : expf(d1);
    return tape_push(t, (Value){
                            .data = e,
                            .prev0 = i_1,
                            .local_grad0 = e,
                        });
}

static inline size_t val_tanh(Tape *t, size_t i_1) {
    if (!t || !t->values)
        return 0;
    mg_dtype th = (sizeof(mg_dtype) == sizeof(double)) ? tanh(t->values[i_1].data)
                                                       : tanhf(t->values[i_1].data);
    return tape_push(t, (Value){
                            .data = th,
                            .prev0 = i_1,
                            .local_grad0 = 1 - th * th,
                        });
}

static inline size_t val_sigmoid(Tape *t, size_t i_1) {
    if (!t || !t->values)
        return 0;
    mg_dtype d1 = t->values[i_1].data;
    mg_dtype z = (sizeof(mg_dtype) == sizeof(double)) ? exp(-fabs(d1)) : expf(-fabsf(d1));
    mg_dtype sg = d1 >= 0 ? 1.0 / (1.0 + z) : z / (1.0 + z);
    return tape_push(t, (Value){
                            .data = sg,
                            .prev0 = i_1,
                            .local_grad0 = sg * (1 - sg),
                        });
}

static inline size_t val_relu(Tape *t, size_t i_1) {
    if (!t || !t->values)
        return 0;
    mg_dtype d1 = t->values[i_1].data;
    return tape_push(t,
                     (Value){
                         .data = (sizeof(mg_dtype) == sizeof(double)) ? fmax(0, d1) : fmaxf(0, d1),
                         .prev0 = i_1,
                         .local_grad0 = d1 > 0 ? 1 : 0,
                     });
}

static inline void print_value(const Tape *t, size_t idx) {
    if (!t || !t->values)
        return;
    Value v = t->values[idx];
    printf("Value(data=%f, grad=%f)\n", v.data, v.grad);
}

MNG_DEF void val_backward(const Tape *t, size_t root_i) {
    if (!t || !t->values)
        return;
    t->values[root_i].grad = 1.0;
    size_t i = root_i + 1;
    while (i-- > t->param_count) {
        Value *v = &t->values[i];
        t->values[v->prev0].grad += v->local_grad0 * v->grad;
        t->values[v->prev1].grad += v->local_grad1 * v->grad;
    }
}

MNG_DEF bool mng_neuron_init(Tape *t, Neuron *n, MgRndFn rnd_fn, void *ctx, size_t in_size) {
    if (!n || in_size == 0)
        return false;
    *n = (Neuron){0};
    if (in_size > SIZE_MAX / sizeof(*n->w)) // overflow
        return false;
    n->w = malloc(in_size * sizeof(*n->w));
    if (!n->w)
        return false;
    for (size_t i = 0; i < in_size; ++i)
        n->w[i] = tape_val(t, rnd_fn(-1.0f, 1.0f, ctx));

    n->b = tape_val(t, rnd_fn(-1.0f, 1.0f, ctx));
    n->in_size = in_size;
    return true;
}

static inline float mng_default_rnd(float min, float max, void *ctx) {
    return ai_rng_range((AiRng *)ctx, min, max);
}

MNG_DEF bool mng_layer_init(Tape *t, Layer *layer, MgRndFn rnd_fn, void *ctx, size_t in_size,
                            size_t out_size, MngAct act) {
    if (!layer || in_size == 0 || out_size == 0)
        return false;
    *layer = (Layer){0};
    if (out_size > SIZE_MAX / sizeof(*layer->neurons)) // overflow
        return false;
    layer->neurons = calloc(out_size, sizeof(*layer->neurons));
    layer->in_size = in_size;
    layer->out_size = out_size;
    layer->act = act;

    for (size_t i = 0; i < out_size; ++i)
        if (!mng_neuron_init(t, &layer->neurons[i], rnd_fn, ctx, in_size)) {
            for (size_t k = 0; k < i; ++k)
                free(layer->neurons[k].w);
            free(layer->neurons);
            *layer = (Layer){0};
            return false;
        }
    return true;
}

MNG_DEF bool mng_mlp_init(Tape *t, Mlp *mlp, const MlpConfig *config) {
    if (!mlp || !config || config->in_size == 0 || config->num_layers == 0 || !config->layer_sizes)
        return false;
    *mlp = (Mlp){0};
    size_t num_layers = config->num_layers;
    const size_t *layer_sizes = config->layer_sizes;
    size_t in_size = config->in_size;
    MgRndFn rnd_fn = config->rnd_fn;
    void *ctx = config->ctx;
    bool is_default_rnd = !rnd_fn;
    AiRng rng;
    if (is_default_rnd) {
        rnd_fn = mng_default_rnd;
        ai_rng_seed(&rng, config->seed);
        ctx = (void *)&rng;
    }
    if (num_layers > SIZE_MAX / sizeof(*mlp->layers)) // overflow
        return false;
    mlp->layers = calloc(num_layers, sizeof(*mlp->layers));
    if (!mlp->layers)
        return false;
    size_t max_size = in_size;
    mlp->num_layers = num_layers;
    for (size_t l = 0; l < num_layers; ++l) {
        size_t curr_in = l > 0 ? layer_sizes[l - 1] : in_size;
        size_t curr_out = layer_sizes[l];
        MngAct act = !config->acts ? MNG_ACT_TANH : config->acts[l];

        if (curr_out > max_size)
            max_size = curr_out;
        if (!mng_layer_init(t, &mlp->layers[l], rnd_fn, ctx, curr_in, curr_out, act)) {
            mng_free_mlp(mlp);
            return false;
        }
        if (act == MNG_ACT_SOFTMAX) {
            if (curr_out > SIZE_MAX / (2 * sizeof(*mlp->layers[l].scratch))) {
                mng_free_mlp(mlp);
                return false;
            }
            mlp->layers[l].scratch = malloc(2 * curr_out * sizeof(*mlp->layers[l].scratch));
            if (!mlp->layers[l].scratch) {
                mng_free_mlp(mlp);
                return false;
            }
        }
    }
    mlp->buf_a = malloc(max_size * sizeof(*mlp->buf_a));
    mlp->buf_b = malloc(max_size * sizeof(*mlp->buf_a));
    if (!mlp->buf_a || !mlp->buf_b) {
        mng_free_mlp(mlp);
        return false;
    }
    t->param_count = t->size;
    return true;
}

MNG_DEF void mng_free_mlp(Mlp *mlp) {
    if (!mlp)
        return;
    for (size_t l = 0; l < mlp->num_layers; ++l) {
        Layer *layer = &mlp->layers[l];
        for (size_t i = 0; i < layer->out_size; ++i)
            free(layer->neurons[i].w);
        free(layer->neurons);
        free(layer->scratch);
    }
    free(mlp->layers);
    free(mlp->buf_a);
    free(mlp->buf_b);
    *mlp = (Mlp){0};
}

static inline size_t mng_neuron_forward(Tape *t, const Neuron *neuron, const size_t *in,
                                        MngAct act) {
    if (!neuron || !in)
        return 0;
    size_t z_i = neuron->b;
    for (size_t i = 0; i < neuron->in_size; ++i)
        z_i = val_add(t, val_mul(t, neuron->w[i], in[i]), z_i);
    switch (act) {
    case MNG_ACT_TANH:
        return val_tanh(t, z_i);
    case MNG_ACT_RELU:
        return val_relu(t, z_i);
    case MNG_ACT_SIGMOID:
        return val_sigmoid(t, z_i);
    default:
        return z_i;
    }
}

static inline void mng_layer_forward(Tape *t, const Layer *layer, const size_t *in, size_t *out) {
    if (!layer || !in)
        return;
    if (layer->act == MNG_ACT_SOFTMAX) {
        size_t n = layer->out_size;
        if (n == 0 || !layer->scratch)
            return;
        size_t *logits = layer->scratch;
        size_t *exps = layer->scratch + n;
        for (size_t i = 0; i < layer->out_size; ++i) {
            Neuron *neuron = &layer->neurons[i];
            size_t z = neuron->b;
            for (size_t j = 0; j < neuron->in_size; ++j) {
                z = val_add(t, val_mul(t, neuron->w[j], in[j]), z);
            }
            logits[i] = z;
        }
        size_t max_idx = logits[0];
        for (size_t i = 1; i < n; ++i) {
            if (t->values[logits[i]].data > t->values[max_idx].data) {
                max_idx = logits[i];
            }
        }
        size_t sum_idx = 0;
        for (size_t i = 0; i < n; ++i) {
            exps[i] = val_exp(t, val_sub(t, logits[i], max_idx));
            sum_idx = (i == 0) ? exps[i] : val_add(t, sum_idx, exps[i]);
        }
        for (size_t i = 0; i < n; ++i) {
            out[i] = val_div(t, exps[i], sum_idx);
        }
        return;
    }
    for (size_t i = 0; i < layer->out_size; ++i) {
        out[i] = mng_neuron_forward(t, &layer->neurons[i], in, layer->act);
    }
}

static inline void mng_mlp_forward(Tape *t, const Mlp *mlp, const size_t *in, size_t *out) {
    if (!mlp || !in)
        return;
    if (mlp->num_layers == 1) {
        mng_layer_forward(t, &mlp->layers[0], in, out);
        return;
    }
    mng_layer_forward(t, &mlp->layers[0], in, mlp->buf_a);
    const size_t *curr_in = mlp->buf_a;
    size_t *curr_out = mlp->buf_b;
    for (size_t l = 1; l < mlp->num_layers - 1; ++l) {
        mng_layer_forward(t, &mlp->layers[l], curr_in, curr_out);
        const size_t *prev_in = curr_in;
        curr_in = curr_out;
        curr_out = (size_t *)prev_in;
    }
    mng_layer_forward(t, &mlp->layers[mlp->num_layers - 1], curr_in, out);
}

#endif /* MNG_IMPLEMENTATION */

#endif /* MNG_H */

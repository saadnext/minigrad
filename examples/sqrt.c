#include <math.h>
#define MNG_IMPLEMENTATION
#include "../minigrad.h"

int main(void) {
    Tape t;
    tape_init(&t, 0);
    Mlp mlp;
    MlpConfig config = {
        .in_size = 1,
        .layer_sizes = (size_t[]){16, 16, 1},
        .acts = (MngAct[]){MNG_ACT_TANH, MNG_ACT_TANH, MNG_ACT_NONE},
        .num_layers = 3,
        .seed = 69,
    };

    mng_mlp_init(&t, &mlp, &config);
    const size_t n_inputs = 100;
    const mg_dtype max_y = sqrt((mg_dtype)n_inputs);
    mg_dtype xs[n_inputs];
    mg_dtype ys[n_inputs];
    double b = 0.99;
    double v[t.param_count] = {};
    for (size_t i = 0; i < n_inputs; ++i) {
        xs[i] = ((mg_dtype)i / n_inputs);
        ys[i] = sizeof(mg_dtype) == sizeof(double) ? sqrt(i) : sqrtf(i);
        // ys[i] /= max_y;
    }

    const size_t EPOCH = 100000;
    // const float lr = 0.15f;
    const size_t batch_size = 32;
    AiRng rng;
    ai_rng_seed(&rng, 69);
    size_t order[n_inputs];
    for (size_t i = 0; i < n_inputs; ++i)
        order[i] = i;
    for (size_t e = 0; e < EPOCH; ++e) {
        mg_dtype epoch_loss = 0.0;
        for (size_t i = n_inputs; i > 1; --i) {
            size_t j = (size_t)ai_rng_range(&rng, 0.0f, (float)i);
            if (j >= i) {
                j = i - 1;
            }
            size_t tmp = order[i - 1];
            order[i - 1] = order[j];
            order[j] = tmp;
        }
        for (size_t start = 0; start < n_inputs; start += batch_size) {
            size_t end = start + batch_size < n_inputs ? start + batch_size : n_inputs;
            size_t count = end - start;
            size_t loss = tape_val(&t, 0.0);

            for (size_t i = start; i < end; ++i) {
                size_t idx = order[i];
                size_t x_idx[1] = {tape_val(&t, xs[idx])};
                size_t pred;
                mng_mlp_forward(&t, &mlp, x_idx, &pred);
                size_t y_idx = tape_val(&t, ys[idx]);
                size_t diff = val_sub(&t, pred, y_idx);
                size_t sq = val_mul(&t, diff, diff);
                loss = val_add(&t, loss, sq);
            }
            loss = val_mul(&t, loss, tape_val(&t, 0.5 / count));
            epoch_loss += t.values[loss].data * count;

            val_backward(&t, loss);
            for (size_t p = 1; p < t.param_count; ++p) {
                float grad = t.values[p].grad;
                v[p] = b * v[p] + (1 - b) * grad * grad;
                t.values[p].data -= (0.003 / sqrt(v[p] + 1e-6)) * grad;
                t.values[p].grad = 0.0;
            }
            tape_reset(&t);
        }
        if (e % 20000 == 0)
            printf("EPOCH: %zu | LOSS: %f\n", e, epoch_loss / n_inputs);
    }
    printf("\nFinal Predictions:\n");
    for (size_t i = 0; i < n_inputs; ++i) {
        size_t x_idx[1] = {tape_val(&t, xs[i])};
        size_t pred;
        mng_mlp_forward(&t, &mlp, x_idx, &pred);
        printf("Inputs: %f | Target: %f | Prediction: %f\n", xs[i] * n_inputs, ys[i],
               t.values[pred].data);
    }
    mng_free_mlp(&mlp);
    tape_free(&t);
    return 0;
}

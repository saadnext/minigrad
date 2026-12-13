#define MNG_IMPLEMENTATION
#include "../minigrad.h"

int main(void) {
    Tape t;
    tape_init(&t, 0);
    Mlp mlp;
    MlpConfig config = {
        .in_size = 2,
        .layer_sizes = (size_t[]){7, 1},
        .acts = (MngAct[]){MNG_ACT_TANH, MNG_ACT_TANH},
        .num_layers = 2,
        .seed = 69,
    };

    mng_mlp_init(&t, &mlp, &config);
    mg_dtype xs[][2] = {
        {0.0, 0.0},
        {1.0, 0.0},
        {0.0, 1.0},
        {1.0, 1.0},
    };
    mg_dtype ys[] = {0.0, 1.0, 1.0, 0.0};
    const size_t EPOCH = 10000;
    const float lr = 0.05f;
    for (size_t e = 0; e < EPOCH; ++e) {
        size_t loss = tape_val(&t, 0.0);
        for (size_t i = 0; i < 4; ++i) {
            size_t x_idx[2] = {tape_val(&t, xs[i][0]), tape_val(&t, xs[i][1])};
            size_t pred;
            mng_mlp_forward(&t, &mlp, x_idx, &pred);
            size_t y_idx = tape_val(&t, ys[i]);
            size_t diff = val_sub(&t, pred, y_idx);
            size_t sq = val_mul(&t, diff, diff);
            loss = val_add(&t, loss, sq);
        }
        loss = val_mul(&t, loss, tape_val(&t, 0.5));
        val_backward(&t, loss);
        for (size_t p = 1; p < t.param_count; ++p) {
            t.values[p].data -= lr * t.values[p].grad;
            t.values[p].grad = 0.0;
        }
        printf("\rEPOCH: %zu | LOSS: %f", e, t.values[loss].data);
        tape_reset(&t);
    }
    printf("\nFinal Predictions:\n");
    for (size_t i = 0; i < 4; ++i) {
        size_t x_idx[2] = {tape_val(&t, xs[i][0]), tape_val(&t, xs[i][1])};
        size_t pred;
        mng_mlp_forward(&t, &mlp, x_idx, &pred);
        printf("Inputs: %f %f | Target: %f | Prediction: %f\n", xs[i][0], xs[i][1], ys[i],
               t.values[pred].data);
    }
    mng_free_mlp(&mlp);
    tape_free(&t);
    return 0;
}

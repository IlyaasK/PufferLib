// Slither env throughput bench: BATCH envs x TICKS ticks, OMP-parallel,
// wall-clock env-ticks/s. Mirrors the training vec shape (1 agent + 15 bots).
#include "ocean/slither/slither.h"
#include <omp.h>
#include <stdio.h>
#include <time.h>

#define BATCH 4096
#define TICKS 5000
#define THREADS 24

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void) {
    Slither* envs = (Slither*)aligned_alloc(64, BATCH * sizeof(Slither));
    if (envs == NULL) { fprintf(stderr, "alloc failed\n"); return 1; }
    obs_t* obs = (obs_t*)malloc((size_t)BATCH * OBS_SIZE * sizeof(obs_t));
    float* act = (float*)malloc((size_t)BATCH * NUM_ATNS * sizeof(float));
    float* rew = (float*)malloc((size_t)BATCH * sizeof(float));
    float* term = (float*)malloc((size_t)BATCH * sizeof(float));

    Dict kwargs = {0};
    dict_set(&kwargs, "num_agents", 1);
    dict_set(&kwargs, "num_bots", 15);
    dict_set(&kwargs, "num_food", 80);
    dict_set(&kwargs, "world_size", 2500);
    dict_set(&kwargs, "reset_on_death", 1);
    for (int i = 0; i < BATCH; i++) {
        memset(&envs[i], 0, sizeof(Slither));
        envs[i].rng = (unsigned int)(i + 1);
        puf_init(&envs[i], &kwargs);
        envs[i].agents[0].observations = obs + (size_t)i * OBS_SIZE;
        envs[i].agents[0].actions = act + (size_t)i * NUM_ATNS;
        envs[i].agents[0].rewards = rew + i;
        envs[i].agents[0].terminals = term + i;
        puf_reset(&envs[i]);
    }
    for (int i = 0; i < BATCH; i++) {
        act[(size_t)i * NUM_ATNS] = 0.0f;
        act[(size_t)i * NUM_ATNS + 1] = 0.0f;
    }

    // Warm-up.
    for (int i = 0; i < BATCH; i++) puf_step(&envs[i]);

    double t0 = now_sec();
#pragma omp parallel for schedule(static) num_threads(THREADS)
    for (int i = 0; i < BATCH; i++) {
        for (int t = 0; t < TICKS; t++) puf_step(&envs[i]);
    }
    double dt = now_sec() - t0;
    double sps = (double)BATCH * TICKS / dt;
    printf("slither bench: %.0f env-ticks/s (%d envs x %d ticks in %.2fs)\n",
        sps, BATCH, TICKS, dt);
    return 0;
}

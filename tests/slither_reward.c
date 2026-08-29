// Reward contracts: dying on a body is not a kill; idle ticks pay nothing;
// only the killer is credited.
#include "ocean/slither/slither.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void bind_agent(Slither* env, obs_t* obs, float* act, float* rew, float* term) {
    env->agents[0].observations = obs;
    env->agents[0].actions = act;
    env->agents[0].rewards = rew;
    env->agents[0].terminals = term;
}

static void setup(Slither* env, int bots, int reset_on_death) {
    memset(env, 0, sizeof(*env));
    Dict kwargs = {0};
    dict_set(&kwargs, "num_agents", 1);
    dict_set(&kwargs, "num_bots", bots);
    dict_set(&kwargs, "num_food", 1);
    dict_set(&kwargs, "world_size", 2500);
    dict_set(&kwargs, "reset_on_death", reset_on_death);
    env->rng = 7;
    puf_init(env, &kwargs);
}

static void lay_horizontal(Snake* s, float x, float y, int n) {
    s->x = x;
    s->y = y;
    s->heading = 0.0f;
    s->alive = true;
    s->boosting = false;
    s->num_segments = n;
    s->grow = 0.0f;
    s->drain = 0.0f;
    for (int i = 0; i < n; i++) {
        s->seg_x[i] = x - i * SEG_SPACING;
        s->seg_y[i] = y;
    }
}

static void park_food(Slither* env) {
    env->food[0].x = 40.0f;
    env->food[0].y = 40.0f;
}

static int fail(const char* name, const char* msg, float rew, float term) {
    fprintf(stderr, "FAIL %s: %s (rew=%.3f term=%.1f)\n", name, msg, rew, term);
    return 1;
}

int main(void) {
    Slither env;
    obs_t obs[OBS_SIZE];
    float act[NUM_ATNS] = {0, 0};
    float rew = 0, term = 0;
    int rc = 0;

    setup(&env, 0, 1);
    bind_agent(&env, obs, act, &rew, &term);
    puf_reset(&env);
    park_food(&env);
    lay_horizontal(&env.snakes[0], 1250.0f, 1250.0f, BASE_SEGMENTS);
    rew = 0;
    term = 0;
    puf_step(&env);
    if (term != 0.0f || fabsf(rew) > 1e-5f) {
        rc |= fail("idle", "idle tick must pay 0 (no alive bonus)", rew, term);
    } else {
        printf("ok idle rew=%.3f\n", rew);
    }
    puf_close(&env);

    setup(&env, 1, 0);
    bind_agent(&env, obs, act, &rew, &term);
    puf_reset(&env);
    park_food(&env);
    lay_horizontal(&env.snakes[1], 1250.0f, 1250.0f, 24);
    lay_horizontal(&env.snakes[0], 1250.0f - 8 * SEG_SPACING, 1250.0f, BASE_SEGMENTS);
    rew = 0;
    term = 0;
    puf_step(&env);
    if (term != 1.0f) {
        rc |= fail("body_death", "agent should die on bot body", rew, term);
    } else if (fabsf(rew - DEATH_REWARD) > 1e-5f) {
        rc |= fail("body_death", "dying on a body must not pay KILL_REWARD", rew, term);
    } else {
        printf("ok body_death rew=%.3f (no kill consolation)\n", rew);
    }
    puf_close(&env);

    setup(&env, 1, 0);
    bind_agent(&env, obs, act, &rew, &term);
    puf_reset(&env);
    park_food(&env);
    lay_horizontal(&env.snakes[0], 1250.0f, 1250.0f, 24);
    lay_horizontal(&env.snakes[1], 1250.0f - 8 * SEG_SPACING, 1250.0f, BASE_SEGMENTS);
    rew = 0;
    term = 0;
    puf_step(&env);
    float want = KILL_REWARD + KILL_PER_SEG * 24.0f;
    if (term != 0.0f || fabsf(rew - want) > 1e-5f) {
        rc |= fail("kill_credit", "killer should get size-scaled kill pay and live", rew, term);
    } else {
        printf("ok kill_credit rew=%.3f kills=%d\n", rew, env.snakes[0].kills);
    }
    puf_close(&env);

    setup(&env, 0, 0);
    bind_agent(&env, obs, act, &rew, &term);
    puf_reset(&env);
    park_food(&env);
    lay_horizontal(&env.snakes[0], 8.0f, 1250.0f, BASE_SEGMENTS);
    env.snakes[0].heading = 3.14159265f;
    rew = 0;
    term = 0;
    puf_step(&env);
    if (term != 1.0f || fabsf(rew - WALL_DEATH_REWARD) > 1e-5f) {
        rc |= fail("wall_death", "wall death must pay WALL_DEATH_REWARD", rew, term);
    } else {
        printf("ok wall_death rew=%.3f\n", rew);
    }
    puf_close(&env);

    return rc;
}

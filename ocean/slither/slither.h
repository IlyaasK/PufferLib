/* Slither: multi-snake growth arena. The trained snake (agent 0) eats pellets,
 * grows, boosts, and tries to make bots crash into its body while avoiding
 * theirs. Death is terminal and respawns the agent immediately; bots respawn
 * on a timer so the world stays populated. Walls kill, like slither.io.
 *
 * Actions: ACT_SIZES {3, 2}
 *   atn[0]: turn {straight, left, right} at TURN_RATE (0 = straight)
 *   atn[1]: boost {off, on}, drains length and drops pellets
 *   FOOD_OBS nearest pellets as rotated offsets /VISION
 *   SNAKE_OBS nearest foreign body points as rotated offsets /VISION
 *   own state: boosting, speed ratio, length fraction, 4 wall distances
 */

#include <math.h>
#include <stdlib.h>
#include "raylib.h"
typedef float obs_t;
#include "pufferenv.h"

#define ACT_SIZES {3, 2}
#define NUM_ATNS 2
#define FOOD_OBS 6
#define SNAKE_OBS 8
#define OBS_SIZE (2 * FOOD_OBS + 2 * SNAKE_OBS + 7)
#ifdef PLATFORM_WEB
#define PUF_STEPS_PER_SEC 90
#endif

#define MAX_AGENTS 16
#define MAX_BOTS 23
#define MAX_SNAKES (MAX_BOTS + MAX_AGENTS)
#define MAX_FOOD 1024
#define SEG_GRID_DIM 16
#define SEG_GRID_CELLS (SEG_GRID_DIM * SEG_GRID_DIM)
#define MAX_SEGMENTS 220
#define BASE_SEGMENTS 10
#define MIN_BOOST_SEGMENTS (BASE_SEGMENTS + 3)
#define SEG_SPACING 6.0f
#define PELLET_RADIUS 7.0f
#define EAT_DIST 18.0f
#define BASE_SPEED 3.2f
#define BOOST_SPEED 6.4f
#define TURN_RATE 0.22f
#define VISION 600.0f
#define EAT_REWARD 1.0f
#define KILL_REWARD 8.0f
#define KILL_PER_SEG 0.2f
#define DEATH_REWARD -1.0f
#define WALL_DEATH_REWARD -8.0f
#define FOOD_RESPAWN_TICKS 60

const Color PUFF_RED = (Color){187, 0, 0, 255};
const Color PUFF_CYAN = (Color){0, 187, 187, 255};
const Color PUFF_WHITE = (Color){241, 241, 241, 255};
const Color PUFF_BACKGROUND = (Color){6, 24, 24, 255};

struct Log {
    float perf;            // pellets eaten per episode
    float score;           // length at death
    float episode_return;
    float episode_length;
    float kills;
    float n;
};

typedef struct Client Client;
struct Client {
    Camera2D camera;
};

typedef struct {
    float x, y;
    float heading;
    int num_segments;
    float grow;            // pending whole segments to append
    float drain;           // pending boost shrinkage
    bool alive;
    bool boosting;
    int respawn;
    int pellets;           // eaten this life
    int kills;             // kills this life
    int life_ticks;        // ticks alive this life
    float life_return;     // reward accumulated this life
    float seg_x[MAX_SEGMENTS];
    float seg_y[MAX_SEGMENTS];
    float wander;          // bot: heading offset target
    int wander_ticks;
} Snake;

typedef struct {
    float x, y;
    float mass;            // 1 = ambient, 2 = death loot (drawn glowing)
    bool active;
    int respawn;           // ambient: ticks until refill
} Pellet;
struct Env {
    Log log;
    Client* client;
    Agent agents[MAX_AGENTS];
    Snake snakes[MAX_SNAKES];
    Pellet food[MAX_FOOD];
    int active_idx[MAX_FOOD];   // indices of active pellets, swap-remove
    int n_active;
    int seg_head[SEG_GRID_CELLS];      // per-cell linked list of segments
    int seg_next[MAX_SNAKES * MAX_SEGMENTS];
    int seg_meta[MAX_SNAKES * MAX_SEGMENTS]; // owner * MAX_SEGMENTS + j
    int num_agents;
    int num_bots;
    int tag;
    int boundary_reached;
    int num_snakes;
    int num_food;
    float world;
    int tick;
    int reset_on_death;
    unsigned int rng;
    int died_this_tick;
};
typedef Env Slither;

static float rndf(Slither* env) {
    return (float)rand_r(&env->rng) / ((float)RAND_MAX + 1.0f);
}

static float wrap_angle(float a) {
    while (a > PI) a -= 2 * PI;
    while (a < -PI) a += 2 * PI;
    return a;
}

static float snake_radius(Snake* s) {
    return 8.0f + fminf(8.0f, s->num_segments * 0.06f);
}

// Reachable arc length behind the head; bounds pairwise collision checks.
static float snake_reach(Snake* s) {
    return s->num_segments * SEG_SPACING + 64.0f;
}

static void pellet_position(Slither* env, Pellet* p) {
    p->x = 32.0f + rndf(env) * (env->world - 64.0f);
    p->y = 32.0f + rndf(env) * (env->world - 64.0f);
    p->mass = 1.0f;
}

// Fresh activation of an inactive slot: caller appends the active index.
static void place_pellet(Slither* env, Pellet* p) {
    pellet_position(env, p);
    p->active = true;
    p->respawn = 0;
    env->active_idx[env->n_active++] = (int)(p - env->food);
}

static void refill_ambient(Slither* env) {
    for (int f = 0; f < env->num_food; f++) {
        Pellet* p = &env->food[f];
        if (p->active) continue;
        if (p->respawn > 0) {
            p->respawn--;
            continue;
        }
        place_pellet(env, p);
    }
}

// Spawn clear of other snakes' bodies so respawns are not instant deaths.
static void spawn_snake(Slither* env, Snake* s) {
    float x = 0, y = 0;
    for (int t = 0; t < 16; t++) {
        x = 128.0f + rndf(env) * (env->world - 256.0f);
        y = 128.0f + rndf(env) * (env->world - 256.0f);
        bool clear = true;
        for (int i = 0; i < env->num_snakes && clear; i++) {
            Snake* o = &env->snakes[i];
            if (o == s || !o->alive) continue;
            float reach = snake_reach(o);
            float dx = o->x - x, dy = o->y - y;
            if (dx * dx + dy * dy < (reach + 128.0f) * (reach + 128.0f)) {
                clear = false;
            }
        }
        if (clear) break;
    }
    s->x = x;
    s->y = y;
    s->heading = rndf(env) * 2 * PI;
    // Food chain: bots spawn across sizes so hunts exist at every tier.
    // Mirror agents all start identical for fair selfplay.
    int len = BASE_SEGMENTS;
    if (s - env->snakes >= env->num_agents) {
        len = BASE_SEGMENTS + (int)(rndf(env) * 60.0f);
    }
    s->num_segments = len;
    s->grow = 0.0f;
    s->drain = 0.0f;
    s->alive = true;
    s->boosting = false;
    s->pellets = 0;
    s->kills = 0;
    s->life_ticks = 0;
    s->life_return = 0.0f;
    for (int i = 0; i < len; i++) {
        s->seg_x[i] = x - cosf(s->heading) * i * SEG_SPACING;
        s->seg_y[i] = y - sinf(s->heading) * i * SEG_SPACING;
    }
}

static void init_world(Slither* env) {
    env->num_snakes = env->num_agents + env->num_bots;
    for (int i = 0; i < env->num_snakes; i++) {
        spawn_snake(env, &env->snakes[i]);
        env->snakes[i].wander = 0.0f;
        env->snakes[i].wander_ticks = 0;
        env->snakes[i].respawn = 0;
    }
    env->n_active = 0;
    for (int i = 0; i < MAX_FOOD; i++) {
        env->food[i].active = false;
    }
    for (int i = 0; i < env->num_food; i++) {
        place_pellet(env, &env->food[i]);
    }
}


static void rotate_into_frame(Snake* s, float x, float y, obs_t* obs,
        float c, float sn) {
    float dx = x - s->x, dy = y - s->y;
    obs[0] = (c * dx + sn * dy) / VISION;
    obs[1] = (-sn * dx + c * dy) / VISION;
}

static void compute_observations(Slither* env) {
    for (int a = 0; a < env->num_agents; a++) {
    Snake* self = &env->snakes[a];
    obs_t* obs = env->agents[a].observations;
    if (!self->alive) {
        memset(obs, 0, OBS_SIZE * sizeof(obs_t));
        continue;
    }
    int idx = 0;
    float c = cosf(self->heading), sn = sinf(self->heading);

    float fd[FOOD_OBS][2];
    float fd_dist[FOOD_OBS];
    for (int k = 0; k < FOOD_OBS; k++) fd_dist[k] = 1e30f;
    for (int k = 0; k < env->n_active; k++) {
        Pellet* p = &env->food[env->active_idx[k]];
        float d2 = (p->x - self->x) * (p->x - self->x)
            + (p->y - self->y) * (p->y - self->y);
        for (int k = 0; k < FOOD_OBS; k++) {
            if (d2 < fd_dist[k]) {
                for (int j = FOOD_OBS - 1; j > k; j--) {
                    fd_dist[j] = fd_dist[j - 1];
                    fd[j][0] = fd[j - 1][0];
                    fd[j][1] = fd[j - 1][1];
                }
                fd_dist[k] = d2;
                fd[k][0] = p->x;
                fd[k][1] = p->y;
                break;
            }
        }
    }
    for (int k = 0; k < FOOD_OBS; k++) {
        if (fd_dist[k] == 1e30f) {
            obs[idx++] = 0;
            obs[idx++] = 0;
        } else {
            rotate_into_frame(self, fd[k][0], fd[k][1], &obs[idx], c, sn);
            idx += 2;
        }
    }
    float sd[SNAKE_OBS][2];
    float sd_dist[SNAKE_OBS];
    for (int k = 0; k < SNAKE_OBS; k++) sd_dist[k] = 1e30f;
    float cell = env->world / SEG_GRID_DIM;
    int cx0 = (int)((self->x - VISION) / cell);
    int cy0 = (int)((self->y - VISION) / cell);
    int cx1 = (int)((self->x + VISION) / cell);
    int cy1 = (int)((self->y + VISION) / cell);
    if (cx0 < 0) cx0 = 0;
    if (cy0 < 0) cy0 = 0;
    if (cx1 >= SEG_GRID_DIM) cx1 = SEG_GRID_DIM - 1;
    if (cy1 >= SEG_GRID_DIM) cy1 = SEG_GRID_DIM - 1;
    for (int gy = cy0; gy <= cy1; gy++) {
        for (int gx = cx0; gx <= cx1; gx++) {
        for (int n = env->seg_head[gy * SEG_GRID_DIM + gx]; n != -1;
                n = env->seg_next[n]) {
            int owner = env->seg_meta[n] / MAX_SEGMENTS;
            if (owner == a) continue;
            int j = env->seg_meta[n] - owner * MAX_SEGMENTS;
            float px = env->snakes[owner].seg_x[j];
            float py = env->snakes[owner].seg_y[j];
            float d2 = (px - self->x) * (px - self->x)
                + (py - self->y) * (py - self->y);
            for (int k = 0; k < SNAKE_OBS; k++) {
                if (d2 < sd_dist[k]) {
                    for (int m = SNAKE_OBS - 1; m > k; m--) {
                        sd_dist[m] = sd_dist[m - 1];
                        sd[m][0] = sd[m - 1][0];
                        sd[m][1] = sd[m - 1][1];
                    }
                    sd_dist[k] = d2;
                    sd[k][0] = px;
                    sd[k][1] = py;
                    break;
                }
            }
        }
        }
    }
    for (int k = 0; k < SNAKE_OBS; k++) {
        if (sd_dist[k] == 1e30f) {
            obs[idx++] = 0;
            obs[idx++] = 0;
        } else {
            rotate_into_frame(self, sd[k][0], sd[k][1], &obs[idx], c, sn);
            idx += 2;
        }
    }

    obs[idx++] = self->boosting ? 1.0f : 0.0f;
    obs[idx++] = (self->boosting ? BOOST_SPEED : BASE_SPEED) / (BASE_SPEED * 2.0f);
    obs[idx++] = (float)self->num_segments / MAX_SEGMENTS;
    obs[idx++] = self->x / VISION;
    obs[idx++] = (env->world - self->x) / VISION;
    obs[idx++] = self->y / VISION;
    obs[idx] = (env->world - self->y) / VISION;
    }
}

// Steer toward desired heading at TURN_RATE; returns chosen turn in [-1, 1].
static float steer(Snake* s, float desired) {
    float diff = wrap_angle(desired - s->heading);
    if (diff > TURN_RATE) diff = TURN_RATE;
    if (diff < -TURN_RATE) diff = -TURN_RATE;
    s->heading = wrap_angle(s->heading + diff);
    return diff / TURN_RATE;
}

// Bots hunt smaller snakes by intercepting ahead of their head, flee bigger
// snakes that turn toward them, and graze pellets otherwise. Wall and body
// probes always override.
static void bot_think(Slither* env, Snake* bot) {
    Snake* prey = NULL;
    Snake* threat = NULL;
    float prey_d2 = 500.0f * 500.0f;
    float threat_d2 = 260.0f * 260.0f;
    float prey_lead_x = 0, prey_lead_y = 0;
    float flee_x = 0, flee_y = 0;
    for (int i = 0; i < env->num_snakes; i++) {
        Snake* o = &env->snakes[i];
        if (o == bot || !o->alive) continue;
        float dx = o->x - bot->x, dy = o->y - bot->y;
        float d2 = dx * dx + dy * dy;
        if (o->num_segments < bot->num_segments && d2 < prey_d2) {
            prey_d2 = d2;
            prey = o;
            float lead = 40.0f + sqrtf(d2) * 0.35f;
            prey_lead_x = o->x + cosf(o->heading) * lead;
            prey_lead_y = o->y + sinf(o->heading) * lead;
        } else if (o->num_segments > bot->num_segments * 1.2f
                && d2 < threat_d2) {
            // Only fear it if its head is actually pointed our way.
            float to_me = wrap_angle(atan2f(-dy, -dx) - o->heading);
            if (fabsf(to_me) < PI * 0.4f) {
                threat_d2 = d2;
                threat = o;
                flee_x = -dx;
                flee_y = -dy;
            }
        }
    }

    float desired = bot->heading;
    bool boost = false;
    if (threat != NULL) {
        desired = atan2f(flee_y, flee_x);
        boost = bot->num_segments > MIN_BOOST_SEGMENTS + 4;
    } else if (prey != NULL) {
        desired = atan2f(prey_lead_y - bot->y, prey_lead_x - bot->x);
        boost = prey_d2 < 420.0f * 420.0f
            && bot->num_segments > MIN_BOOST_SEGMENTS + 4;
    } else {
        Pellet* target = NULL;
        float best = 1e30f;
        for (int k = 0; k < env->n_active; k++) {
            Pellet* p = &env->food[env->active_idx[k]];
            float dx = p->x - bot->x, dy = p->y - bot->y;
            float d2 = dx * dx + dy * dy;
            if (d2 < best && d2 < 800.0f * 800.0f) {
                best = d2;
                target = p;
            }
        }
        if (target != NULL) {
            desired = atan2f(target->y - bot->y, target->x - bot->x);
        } else {
            bot->wander_ticks--;
            if (bot->wander_ticks <= 0) {
                bot->wander = (rndf(env) - 0.5f) * 2.0f;
                bot->wander_ticks = 60 + (int)(rndf(env) * 180.0f);
            }
            desired = bot->heading + bot->wander * 0.4f;
        }
    }

    float margin = 160.0f;
    if (bot->x < margin || bot->y < margin
            || bot->x > env->world - margin || bot->y > env->world - margin) {
        desired = atan2f(env->world * 0.5f - bot->y,
            env->world * 0.5f - bot->x);
        boost = false;
    }

    // Probe ahead; any foreign body near it swerves the bot sideways.
    float px = bot->x + cosf(desired) * 42.0f;
    float py = bot->y + sinf(desired) * 42.0f;
    for (int i = 0; i < env->num_snakes; i++) {
        Snake* o = &env->snakes[i];
        if (o == bot || !o->alive) continue;
        for (int j = 0; j < o->num_segments; j += 2) {
            float dx = o->seg_x[j] - px, dy = o->seg_y[j] - py;
            if (dx * dx + dy * dy < 30.0f * 30.0f) {
                float cross = cosf(bot->heading) * dy - sinf(bot->heading) * dx;
                desired = bot->heading + (cross > 0 ? -PI * 0.5f : PI * 0.5f);
                i = env->num_snakes;
                break;
            }
        }
    }
    bot->boosting = boost && bot->num_segments > MIN_BOOST_SEGMENTS;
    steer(bot, desired);
}
static void drop_pellet_at(Slither* env, float x, float y, float mass) {
    for (int f = env->num_food; f < MAX_FOOD; f++) {
        Pellet* p = &env->food[f];
        if (!p->active) {
            p->x = x;
            p->y = y;
            p->mass = mass;
            p->active = true;
            env->active_idx[env->n_active++] = f;
            return;
        }
    }
}

static void drop_body_pellets(Slither* env, Snake* s) {
    // Every 2nd segment at double mass: ~100% of the body returns as
    // glowing loot, the visible payoff that makes hunting worthwhile.
    for (int j = 0; j < s->num_segments; j += 2) {
        drop_pellet_at(env, s->seg_x[j], s->seg_y[j], 2.0f);
    }
}

// Append/drop tail segments from fractional growth and boost drain.
static void update_length(Slither* env, Snake* s) {
    while (s->grow >= 1.0f && s->num_segments < MAX_SEGMENTS) {
        s->grow -= 1.0f;
        int last = s->num_segments;
        s->seg_x[last] = s->seg_x[last - 1];
        s->seg_y[last] = s->seg_y[last - 1];
        s->num_segments++;
    }
    if (s->grow >= 1.0f) s->grow = 1.0f; // capped snakes bank no extra mass
    while (s->drain >= 1.0f && s->num_segments > MIN_BOOST_SEGMENTS) {
        s->drain -= 1.0f;
        s->num_segments--;
        // Boost trails shed mass as pellets, slither-style.
        drop_pellet_at(env, s->seg_x[s->num_segments],
            s->seg_y[s->num_segments], 1.0f);
    }
    if (s->drain > 0.0f && s->num_segments <= MIN_BOOST_SEGMENTS) {
        s->drain = 0.0f;
        s->boosting = false;
    }
}

static void move_snake(Slither* env, Snake* s) {
    float speed = s->boosting ? BOOST_SPEED : BASE_SPEED;
    s->x += cosf(s->heading) * speed;
    s->y += sinf(s->heading) * speed;
    s->seg_x[0] = s->x;
    s->seg_y[0] = s->y;
    // Distance constraint: each segment trails the previous one at fixed spacing.
    for (int i = 1; i < s->num_segments; i++) {
        float dx = s->seg_x[i] - s->seg_x[i - 1];
        float dy = s->seg_y[i] - s->seg_y[i - 1];
        float d2 = dx * dx + dy * dy;
        if (d2 > SEG_SPACING * SEG_SPACING) {
            float d = sqrtf(d2);
            float k = (d - SEG_SPACING) / d;
            s->seg_x[i] -= dx * k;
            s->seg_y[i] -= dy * k;
        }
    }
    if (s->boosting) {
        s->drain += 1.0f / 24.0f;
        update_length(env, s);
    }
}

static void eat_pellets(Slither* env, Snake* s) {
    for (int k = 0; k < env->n_active; k++) {
        Pellet* p = &env->food[env->active_idx[k]];
        float dx = p->x - s->x, dy = p->y - s->y;
        if (dx * dx + dy * dy >= EAT_DIST * EAT_DIST) continue;
        s->grow += p->mass;
        s->pellets++;
        update_length(env, s);
        int a = (int)(s - env->snakes);
        if (a < env->num_agents) {
            env->agents[a].rewards[0] += EAT_REWARD * p->mass;
        }
        if (p - env->food < env->num_food) {
            p->active = false;
            p->respawn = FOOD_RESPAWN_TICKS;
            env->n_active--;
            env->active_idx[k] = env->active_idx[env->n_active];
            k--;
        } else {
            p->active = false;
            env->n_active--;
            env->active_idx[k] = env->active_idx[env->n_active];
            k--;
        }
    }
}


// Per-tick uniform grid over body segments. Rebuilt after movement; queries
// (collisions, observations) walk cells instead of scanning every snake.
static void seg_grid_build(Slither* env) {
    float cell = env->world / SEG_GRID_DIM;
    for (int i = 0; i < SEG_GRID_CELLS; i++) {
        env->seg_head[i] = -1;
    }
    int n = 0;
    for (int i = 0; i < env->num_snakes; i++) {
        Snake* s = &env->snakes[i];
        if (!s->alive) continue;
        for (int j = 0; j < s->num_segments; j++) {
            int cx = (int)(s->seg_x[j] / cell);
            int cy = (int)(s->seg_y[j] / cell);
            if (cx < 0) cx = 0;
            if (cy < 0) cy = 0;
            if (cx >= SEG_GRID_DIM) cx = SEG_GRID_DIM - 1;
            if (cy >= SEG_GRID_DIM) cy = SEG_GRID_DIM - 1;
            int c = cy * SEG_GRID_DIM + cx;
            env->seg_next[n] = env->seg_head[c];
            env->seg_meta[n] = i * MAX_SEGMENTS + j;
            env->seg_head[c] = n;
            n++;
        }
    }
}

// Nearest foreign body segment to (x, y) within r, via the grid. Returns the
// owning snake index or -1.
static int seg_grid_hit(Slither* env, float x, float y, int self, float r) {
    float cell = env->world / SEG_GRID_DIM;
    int cx = (int)(x / cell);
    int cy = (int)(y / cell);
    if (cx < 0) cx = 0;
    if (cy < 0) cy = 0;
    if (cx >= SEG_GRID_DIM) cx = SEG_GRID_DIM - 1;
    if (cy >= SEG_GRID_DIM) cy = SEG_GRID_DIM - 1;
    for (int gy = cy - 1; gy <= cy + 1; gy++) {
        for (int gx = cx - 1; gx <= cx + 1; gx++) {
            if (gx < 0 || gy < 0 || gx >= SEG_GRID_DIM
                    || gy >= SEG_GRID_DIM) continue;
            for (int n = env->seg_head[gy * SEG_GRID_DIM + gx]; n != -1;
                    n = env->seg_next[n]) {
                int owner = env->seg_meta[n] / MAX_SEGMENTS;
                if (owner == self) continue;
                int j = env->seg_meta[n] - owner * MAX_SEGMENTS;
                float dx = x - env->snakes[owner].seg_x[j];
                float dy = y - env->snakes[owner].seg_y[j];
                float rr = r + snake_radius(&env->snakes[owner]);
                if (dx * dx + dy * dy < rr * rr) {
                    return owner;
                }
            }
        }
    }
    return -1;
}
void puf_reset(Slither* env) {
    init_world(env);
    seg_grid_build(env);
    compute_observations(env);
}

static void deaths(Slither* env) {
    int dead[MAX_SNAKES] = {0};
    int killer_of[MAX_SNAKES];
    int reset_world = 0;
    for (int i = 0; i < env->num_snakes; i++) {
        killer_of[i] = -1;
        Snake* s = &env->snakes[i];
        if (!s->alive) continue;
        float m = snake_radius(s);
        if (s->x < m || s->y < m || s->x > env->world - m
                || s->y > env->world - m) {
            dead[i] = 1;
        }
    }
    for (int i = 0; i < env->num_snakes; i++) {
        Snake* a = &env->snakes[i];
        if (!a->alive || dead[i]) continue;
        int killer = seg_grid_hit(env, a->x, a->y, i, snake_radius(a));
        if (killer >= 0) {
            dead[i] = 1;
            killer_of[i] = killer;
        }
    }
    // Credit the killer first so a same-tick trade is on the death transition.
    for (int i = 0; i < env->num_snakes; i++) {
        if (!dead[i]) continue;
        Snake* s = &env->snakes[i];
        env->died_this_tick = 1;
        s->alive = false;
        drop_body_pellets(env, s);
        int killer = killer_of[i];
        if (killer >= 0) {
            env->snakes[killer].kills++;
            if (killer < env->num_agents && killer != i) {
                env->agents[killer].rewards[0] += KILL_REWARD
                    + KILL_PER_SEG * (float)env->snakes[killer].num_segments;
            }
        }
    }
    for (int i = 0; i < env->num_snakes; i++) {
        if (!dead[i]) continue;
        Snake* s = &env->snakes[i];
        if (i < env->num_agents) {
            Agent* a = &env->agents[i];
            a->rewards[0] += (killer_of[i] < 0) ? WALL_DEATH_REWARD : DEATH_REWARD;
            a->terminals[0] = 1.0f;
            env->log.perf += s->pellets;
            env->log.score += s->num_segments;
            env->log.episode_return += s->life_return + a->rewards[0];
            env->log.episode_length += s->life_ticks;
            env->log.kills += s->kills;
            env->log.n += 1;
            if (env->num_agents == 1 && env->reset_on_death) {
                reset_world = 1;
            } else {
                s->respawn = 60;
            }
        } else {
            s->respawn = 60;
        }
    }
    if (reset_world) {
        init_world(env);
    }
}

// Desktop: A/D tank steer. Web: WASD/arrows as screen directions.
static void human_controls(Slither* env) {
#ifdef PLATFORM_WEB
    Snake* s = &env->snakes[0];
    env->agents[0].actions[0] = 0;
    if (s->alive) {
        int kx = 0, ky = 0;
        int has_dir = 0;
        float desired = 0.0f;
        if (IsKeyDown(KEY_A) || IsKeyDown(KEY_LEFT)) kx -= 1;
        if (IsKeyDown(KEY_D) || IsKeyDown(KEY_RIGHT)) kx += 1;
        if (IsKeyDown(KEY_W) || IsKeyDown(KEY_UP)) ky -= 1;
        if (IsKeyDown(KEY_S) || IsKeyDown(KEY_DOWN)) ky += 1;
        if (kx != 0 || ky != 0) {
            desired = atan2f((float)ky, (float)kx);
            has_dir = 1;
        } else if (env->client != NULL && IsWindowReady()
                && GetTouchPointCount() > 0) {
            Vector2 t = GetScreenToWorld2D(GetTouchPosition(0),
                env->client->camera);
            desired = atan2f(t.y - s->y, t.x - s->x);
            has_dir = 1;
        }
        if (has_dir) {
            float diff = wrap_angle(desired - s->heading);
            if (diff < -0.35f * TURN_RATE) {
                env->agents[0].actions[0] = 1;
            } else if (diff > 0.35f * TURN_RATE) {
                env->agents[0].actions[0] = 2;
            }
        }
    }
    env->agents[0].actions[1] =
        (IsKeyDown(KEY_SPACE) || GetTouchPointCount() >= 2) ? 1 : 0;
#else
    if (IsKeyDown(KEY_A) || IsKeyDown(KEY_LEFT)) {
        env->agents[0].actions[0] = 1;
    } else if (IsKeyDown(KEY_D) || IsKeyDown(KEY_RIGHT)) {
        env->agents[0].actions[0] = 2;
    } else {
        env->agents[0].actions[0] = 0;
    }
    env->agents[0].actions[1] =
        (IsKeyDown(KEY_SPACE) || IsKeyDown(KEY_W) ||
         IsMouseButtonDown(MOUSE_BUTTON_LEFT)) ? 1 : 0;
#endif
}

void puf_step(Slither* env) {
    for (int a = 0; a < env->num_agents; a++) {
        env->agents[a].rewards[0] = 0.0f;
        env->agents[a].terminals[0] = 0.0f;
    }
#ifdef PLATFORM_WEB
    human_controls(env);
#endif
    env->tick++;

    for (int a = 0; a < env->num_agents; a++) {
        Snake* s = &env->snakes[a];
        if (!s->alive) {
            if (--s->respawn <= 0) {
                spawn_snake(env, s);
            }
            continue;
        }
        s->life_ticks++;
        float act = env->agents[a].actions[0];
        float turn = act < 0.5f ? 0.0f
            : (act < 1.5f ? -TURN_RATE : TURN_RATE);
        s->heading = wrap_angle(s->heading + turn);
        s->boosting = env->agents[a].actions[1] > 0.5f
            && s->num_segments > MIN_BOOST_SEGMENTS;
    }
    for (int i = env->num_agents; i < env->num_snakes; i++) {
        Snake* bot = &env->snakes[i];
        if (bot->alive) {
            bot->life_ticks++;
            bot_think(env, bot);
        } else if (--bot->respawn <= 0) {
            spawn_snake(env, bot);
        }
    }

    for (int i = 0; i < env->num_snakes; i++) {
        Snake* s = &env->snakes[i];
        if (s->alive) {
            move_snake(env, s);
            eat_pellets(env, s);
        }
    }
    refill_ambient(env);
    seg_grid_build(env);
    env->died_this_tick = 0;
    deaths(env);
    for (int a = 0; a < env->num_agents; a++) {
        if (env->agents[a].terminals[0] == 0.0f) {
            env->snakes[a].life_return += env->agents[a].rewards[0];
        }
    }
    if (env->died_this_tick) {
        seg_grid_build(env);
    }
    compute_observations(env);
}

void puf_render(Slither* env) {
    if (env->client == NULL) {
        env->client = (Client*)calloc(1, sizeof(Client));
    }
    if (!IsWindowReady()) {
#ifdef PLATFORM_WEB
        InitWindow(1920, 1080, "Slither — you vs 15 trained agents");
#else
        InitWindow(1280, 720, "Slither — you vs 15 trained agents");
#endif
        SetTargetFPS(60);
    }
#ifndef PLATFORM_WEB
    if (IsKeyDown(KEY_ESCAPE)) {
        exit(0);
    }
    if (IsKeyDown(KEY_LEFT_SHIFT)) {
        human_controls(env);
    }
#endif

    int sw = GetScreenWidth();
    int sh = GetScreenHeight();
    Snake* self = &env->snakes[0];
    if (self->alive) {
        env->client->camera.target = (Vector2){self->x, self->y};
    }
    env->client->camera.offset = (Vector2){(float)sw * 0.5f, (float)sh * 0.5f};
    env->client->camera.zoom = fmaxf(0.55f, fminf((float)sw, (float)sh) / 1100.0f);

    BeginDrawing();
    ClearBackground(PUFF_BACKGROUND);
    BeginMode2D(env->client->camera);

    float w = env->world;
    DrawRectangleLinesEx((Rectangle){0, 0, w, w}, 8.0f, PUFF_RED);
    for (float g = 0; g <= w; g += 250.0f) {
        DrawLineEx((Vector2){g, 0}, (Vector2){g, w}, 1.0f, (Color){20, 45, 45, 255});
        DrawLineEx((Vector2){0, g}, (Vector2){w, g}, 1.0f, (Color){20, 45, 45, 255});
    }

    for (int k = 0; k < env->n_active; k++) {
        Pellet* p = &env->food[env->active_idx[k]];
        if (p->mass > 1.0f) {
            DrawCircleV((Vector2){p->x, p->y}, 16.0f,
                (Color){255, 210, 60, 70});
            DrawCircleV((Vector2){p->x, p->y}, 10.0f,
                (Color){255, 230, 110, 255});
        } else {
            DrawCircleV((Vector2){p->x, p->y}, PELLET_RADIUS + 2.0f,
                (Color){70, 255, 130, 255});
        }
    }


    for (int i = env->num_snakes - 1; i >= 0; i--) {
        Snake* s = &env->snakes[i];
        if (!s->alive) continue;
        Color body;
        if (i == 0) {
            body = PUFF_CYAN;
        } else if (i < env->num_agents) {
            body = (Color){200, 50 + (i * 13) % 80, 50, 255};
        } else {
            body = (Color){200 + (i * 9) % 55, 90 + (i * 31) % 80,
                60 + (i * 57) % 60, 255};
        }
        float r = snake_radius(s);
        for (int j = s->num_segments - 1; j >= 1; j--) {
            DrawCircleV((Vector2){s->seg_x[j], s->seg_y[j]}, r, body);
        }
        Color head = i == 0 ? PUFF_WHITE : body;
        DrawCircleV((Vector2){s->x, s->y}, r + 1.0f, head);
    }
    EndMode2D();

    char hud[160];
    if (!self->alive) {
        snprintf(hud, sizeof(hud),
            "YOU DIED   length %d   kills %d   respawning...",
            self->num_segments, self->kills);
    } else {
        snprintf(hud, sizeof(hud),
            "YOU  length %d   kills %d    WASD/arrows   space boosts",
            self->num_segments, self->kills);
    }
    DrawText(hud, 20, 18, 22, PUFF_WHITE);
    DrawText("cyan = you     red = trained agents", 20, 48, 18, PUFF_CYAN);
    EndDrawing();
    puf_web_vsync();
}

void puf_close(Slither* env) {
    if (env->client != NULL) {
        CloseWindow();
        free(env->client);
        env->client = NULL;
    }
}

void puf_init(Env* env, Dict* kwargs) {
    Slither* e = (Slither*)env;
    DictItem* na = dict_find(kwargs, "num_agents");
    e->num_agents = na ? (int)na->value : 1;
    if (e->num_agents < 1) e->num_agents = 1;
    if (e->num_agents > MAX_AGENTS) e->num_agents = MAX_AGENTS;
    DictItem* rod = dict_find(kwargs, "reset_on_death");
    e->reset_on_death = rod ? (int)rod->value : 1;
    e->num_bots = (int)dict_get(kwargs, "num_bots");
    if (e->num_bots < 0) e->num_bots = 0;
    if (e->num_bots > MAX_BOTS) e->num_bots = MAX_BOTS;
    e->num_food = (int)dict_get(kwargs, "num_food");
    if (e->num_food <= 0) {
        e->num_food = 512;
    }
    if (e->num_food > MAX_FOOD) e->num_food = MAX_FOOD;
    e->world = (float)dict_get(kwargs, "world_size");
    if (e->world < 500.0f) e->world = 4000.0f;
    e->client = NULL;
    for (int a = 0; a < e->num_agents; a++) {
        e->agents[a].policy = 0;
        e->agents[a].action_mask = NULL;
    }
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "kills", log->kills);
    dict_set(out, "n", log->n);
}

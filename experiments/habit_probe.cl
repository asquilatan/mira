#define HABITS 7
#define MOVES 218

__kernel void score(
    __global const uchar *masks, __global const int *counts,
    __global const int *contexts, __global const int *targets,
    __global const float *weights, const int mixture,
    __global float *results, __global float *gradients, const int train
) {
    int row = get_global_id(0);
    int n = counts[row];
    int target = targets[row];
    __global const uchar *bits = masks + row * MOVES;
    __global const float *w = weights + contexts[row] * HABITS;
    __global float *gradient = gradients + row * HABITS;
    float sum = 0.0f;
    float best = -INFINITY;
    int top = 0;
    float observed = 0.0f;

    if (mixture) {
        int sizes[HABITS] = {0};
        float mass[HABITS];
        float selected[HABITS];
        for (int move = 0; move < n; move++)
            for (int habit = 0; habit < HABITS; habit++)
                sizes[habit] += (bits[move] >> habit) & 1;

        float highest = w[0];
        for (int habit = 1; habit < HABITS; habit++)
            highest = fmax(highest, w[habit]);
        for (int habit = 0; habit < HABITS; habit++) {
            mass[habit] = exp(w[habit] - highest);
            sum += mass[habit];
            selected[habit] = sizes[habit] ?
                ((bits[target] >> habit) & 1) / (float)sizes[habit] : 1.0f / n;
            observed += mass[habit] * selected[habit];
        }
        if (train) {
            for (int habit = 0; habit < HABITS; habit++)
                gradient[habit] = mass[habit] / sum - mass[habit] * selected[habit] / observed;
        } else {
            for (int move = 0; move < n; move++) {
                float value = 0.0f;
                for (int habit = 0; habit < HABITS; habit++) {
                    float share = sizes[habit] ?
                        ((bits[move] >> habit) & 1) / (float)sizes[habit] : 1.0f / n;
                    value += mass[habit] * share;
                }
                if (value > best) {
                    best = value;
                    top = move;
                }
            }
        }
    } else {
        float logits[MOVES];
        for (int move = 0; move < n; move++) {
            float value = 0.0f;
            for (int habit = 0; habit < HABITS; habit++)
                value += w[habit] * ((bits[move] >> habit) & 1);
            logits[move] = value;
            if (value > best) {
                best = value;
                top = move;
            }
        }
        float expected[HABITS] = {0.0f};
        for (int move = 0; move < n; move++) {
            float value = exp(logits[move] - best);
            sum += value;
            if (move == target)
                observed = value;
            if (train)
                for (int habit = 0; habit < HABITS; habit++)
                    expected[habit] += value * ((bits[move] >> habit) & 1);
        }
        if (train)
            for (int habit = 0; habit < HABITS; habit++)
                gradient[habit] = expected[habit] / sum - ((bits[target] >> habit) & 1);
    }

    results[2 * row] = log(sum) - log(observed);
    results[2 * row + 1] = top == target;
}

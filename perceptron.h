#ifndef PERCEPTRON_H
#define PERCEPTRON_H

#include <stdbool.h>

typedef struct settings_t {
    float learning_rate;
    int max_epochs;
    bool enable_learning_rate_decay;
} PerceptronSettings;

float calculateNetInput(float inputs[2], float *weights, float bias);
int calculateStepFunction(float netInput);
PerceptronSettings getDefaultSettings();

void initialiseTrainingLoop(float training_inputs[4][2], float *weights, float *targets, float *bias, int max_epochs, float learning_rate, bool enable_learning_rate_decay);

#endif

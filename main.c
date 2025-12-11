#include <stdio.h>
#include "perceptron.h"

int main() {

    // AND gate training data
    float training_inputs[4][2] = {
        {0.0f, 0.0f}, // x1, x2 -> 0
        {0.0f, 1.0f}, // x1, x2 -> 0
        {1.0f, 0.0f}, // x1, x2 -> 0
        {1.0f, 1.0f} // x1, x2 -> 1
    };

    float targets[4] = {0, 0, 0, 1};

    float weights[2] = {0.0f, 0.0f};
    float bias = 0.0f;

    PerceptronSettings settings = getDefaultSettings();

    // Evaluate before training
    float preNet = calculateNetInput(training_inputs[0], weights, bias);
    int preOut = calculateStepFunction(preNet);

    printf("PRE-TRAINING:\n");
    for (int i = 0; i < 4; i++) {
        float pre_net = calculateNetInput(training_inputs[i], weights, bias);
        int pre_out = calculateStepFunction(pre_net);
        printf("[%d, %d] → %d (pre_net=%f)\n",
            (int)training_inputs[i][0],
            (int)training_inputs[i][1],
            pre_out,
            pre_net);
    }

    // Train perceptron - We mutate original vars to allow for efficient space complexity
    initialiseTrainingLoop(training_inputs, weights, targets, 
                           &bias, 
                           settings.max_epochs, 
                           settings.learning_rate, 
                           settings.enable_learning_rate_decay);

    // Post training evaluation
    float postNet = calculateNetInput(training_inputs[0], weights, bias);
    int postOut = calculateStepFunction(postNet);

    printf("POST-TRAINING:\n");
    for (int i = 0; i < 4; i++) {
    float net = calculateNetInput(training_inputs[i], weights, bias);
    int out = calculateStepFunction(net);
    printf("[%d, %d] → %d (net=%f)\n",
           (int)training_inputs[i][0],
           (int)training_inputs[i][1],
           out,
           net);
    }

    return 0;
}

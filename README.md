# Perceptron in C

A simple perceptron implemented in C that learns to predict the outcome of an AND gate given two inputs. 

## How to build

Ensure you have a compiler installed on your system. MacOS and most Linux OS will have gcc pre-installed.

1. Clone the repository

2. Cd into the cloned repository and run the following command:
```gcc main.c perceptron.c -o perceptron```

Make sure to swap gcc for another compiler should you be using an alternate.

3. The code will now be compiled and you should have a new perceptron.exe file. Run the following in the same terminal:
```./perceptron```

4. That's it! You should see the pre-training and post-training logs outputted to the console.
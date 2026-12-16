# Next Gymnasium RL

The following shows the results of using the DQN algorithm for Pong inference.

<p align="center">
    <img src="docs/gifs/pong_dqn_inference.gif" alt="Pong inference demo" width="360" height="240">
</p>

## Install

This project is recommended to run in an independent conda virtual environment, and you can use the following brief steps to install and set it up.

    conda create -n next_gynasium_rl python=3.12
    conda activate next_gynasium_rl
    python -m pip install -r ./requirements.txt


## Train

After that, you can go to the training folder for direct training and running tests. Below is an example using the DQN algorithm.

    conda activate next_gynasium_rl
    cd ./Train
    python ./DQN_main.py
    


## Inference

After the training is finished, you can use the trained weight files for inference and testing. Here are the steps for testing using the DQN algorithm.

    conda activate next_gynasium_rl
    cd ./Inference
    python ./DQN_main.py



## Show

You can see videos of some models' successful demos in the gifs under docs in the current project.



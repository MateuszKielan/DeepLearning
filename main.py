import math
import typing

class NN:
    def __init__(self, input_x, target):
        """
        This function initializes NN with its 

        Args:
            input_x(Arr): input values 
            target(Arr): target values
    
        """

        # Main Network Parameters
        self.input_nodes = 2
        self.hidden_layers = 3 
        self.output_nodes = 2 

        # Initialize the main input and target
        self.input_x = input_x 
        self.target = target

        #---------------------
        # Inittialize Weights
        #---------------------

        # Layer 1: Inputs -> Sigmoid Activation
        self.w = [
            [1,-1],
            [1,-1],
            [1,-1]
        ]
        self.b =[0,0,0]
        
        # Layer 2: Sigmoid Activation  -> Softmax Activation
        self.v = [
            [1, -1, -1],
            [1, -1, -1]
        ]
        self.c = [0,0]


if __name__ == "main":
    input_x = [1,-1]

    
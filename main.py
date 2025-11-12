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

        # Layer 1 weights: Inputs -> Sigmoid Activation
        self.w = [
            [1,1,1],
            [-1,-1,-1]
        ]
        self.b =[0,0,0]
        
        # Layer 2 weights: Sigmoid Activation  -> Softmax Activation
        self.v = [
            [1, -1, -1],
            [1, -1, -1]
        ]
        self.c = [0,0]

        # Forward Pass variables
        self.k = [0, 0, 0]         
        self.h = [0, 0, 0]         
        self.o = [0, 0]              
        self.y = [0, 0]   
        self.loss = 0

        # Backward Pass variables


    def sigmoid(self, z):
        """
        This function applies the sigmoid activation function to the linear layer provided 

        Args:
            z (float): result of a linear layer
        Return:
            res (float): z after sigmoid activation
        """

        res = 1 / (1 + math.exp(-z))
        return res


    def softmax(self, o):
        """
        
        Args:
            o (list): linear outputs
        Returns:
            y (list): softmax probabilities
        """

        exp_o = [math.exp(o[i]) for i in range(len(o))] # Numerator
        sum_exp = sum(exp_o)                            # Denominator

        y = [exp_o[i] / sum_exp for i in range(len(o))]

        return y
    

    def forward(self):
        """
        This function performs the forward pass on the defined NN

        Args:
            None
        Return:
            loss (flaot): loss calculated after the forward pass
        """
        
        # First linear computation. Stored in k as suggested in the assignment
        for i in range(self.hidden_layers):
            self.k[i] = self.b[i]              # Initialize the bias first as it gets added only once
            for j in range(self.input_nodes):
                self.k[i] += self.w[j][i] * self.input_x[j]

        # Apply the sigmoid activation to the linear layer. Stored in h as suggested in the assignment
        for i in range(self.hidden_layers):
            self.h[i] = self.sigmoid(self.k[i])

        # Second linear computation. Stored in o
        for i in range(self.output_nodes):
            self.o[i] = self.c[i]
            for j in range(self.hidden_layers):
                self.o[i] += self.v[i][j] * self.h[j]

        # Applying softmax activation to the second linear layer
        self.y = self.softmax(self.o)

        # Compute loss from task 1 
        self.loss = -math.log(self.y[self.target])
        
        return self.loss
    
if __name__ == "main":
    input_x = [1,-1]

    
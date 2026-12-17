import java.util.Arrays;
import java.util.Random;

public class MLP {

    public static double learning_rate = 0.1;          // learning_rate

    public static void main(String[] args){

        // total # iterations
        int num_epoch = 5000;

        int num_input = 4;

        // initialize random weights, inputs
        int[] x = new int[2];
        double w11 = 0.2;   //0.2
        double w12 = 0.3;
        double w21 = 0.6;
        double w22 = 0.3;
        double b1 = 0;
        double b2 = 0;
        double b3 = 0;
        double v1 = 0.4;
        double v2 = 0.8;
        double trackETotal = 100;
        double trackIndex = 0;
        double track00 = 100;
        double lowest00 = 100;
        double track00Index = 0;

        // # training
        for(int i = 0; i < num_epoch; i++)
        {
            // Set sum of errors of 4 inputs to 0
            double ETotal = 0;
            // 4 inputs repetition
            for (int j = 0; j < num_input; j++)
            {
                // Get MSE
                int[] xHat = new int[2];
                double[] MSE = new double[4];
                for (int k = 0; k < num_input; k++)
                {
                    xDecider(xHat, k);
                    int xHat1 = xHat[0];
                    int xHat2 = xHat[1];
                    MSE[k] = getMSE(xHat1,xHat2,v1,v2,b3,w11,w21,w12,w22,b1,b2);
                }
                double averageError = averageMSE(MSE);
                System.out.println(Arrays.toString(MSE));
                System.out.println("MSE: " + averageError);

                // get input x
                xDecider(x, j);
                int x1 = x[0];
                int x2 = x[1];

                System.out.println("(" + x1 + ", " + x2 +") #" + (i+1));

                // Feedforwarding
                double y = XOR(x1, x2);
                double in_h1 = w11*x1 + w21*x2 + b1;
                double out_h1 = ReLU(in_h1);
                double in_h2 = w12*x1 + w22*x2 + b2;
                double out_h2 = ReLU(in_h2);
                double in_y = v1*out_h1 + v2*out_h2 + b3;
                double out_y = Sigmoid(in_y);
                double E = (y - out_y) * (y - out_y);

                printFeedForward(y, in_h1, out_h1, in_h2, out_h2, in_y, out_y, E);

                // Trained weights
                double v1Plus = updateOutLayer(v1, out_y, y, out_h1);
                double v2Plus = updateOutLayer(v2, out_y, y, out_h2);
                double b3Plus = updateOutLayer(b3, out_y, y, 1);
                double w11Plus = updateHiddenLayer(w11, out_y, y, v1, ReLUDiff(in_h1), x1);
                double w21Plus = updateHiddenLayer(w21, out_y, y, v1, ReLUDiff(in_h1), x2);
                double w12Plus = updateHiddenLayer(w12, out_y, y, v2, ReLUDiff(in_h2), x1);
                double w22Plus = updateHiddenLayer(w22, out_y, y, v2, ReLUDiff(in_h2), x2);
                double b1Plus = updateHiddenLayer(b1, out_y, y, v1, ReLUDiff(in_h1), 1);
                double b2Plus = updateHiddenLayer(b2, out_y, y, v2, ReLUDiff(in_h2), 1);

                // Updated weights
                v1 = v1Plus;
                v2 = v2Plus;
                w11 = w11Plus;
                w21 = w21Plus;
                w12 = w12Plus;
                w22 = w22Plus;
                b1 = b1Plus;
                b2 = b2Plus;
                b3 = b3Plus;

                printUpdatedWeights(v1, v2, b3, w11, w21, w12, w22, b1, b2);

                //Track the lowest error
                ETotal += E;
                if (j == num_input - 1)
                {
                    System.out.println("ETotal is: " + ETotal);
                }
                if (j == 0)
                {
                    track00 = E;
                }
            }
            if (track00 <= lowest00)
            {
                lowest00 = track00;
                track00Index = i+1;
            }
            if (ETotal <= trackETotal)
            {
                trackETotal = ETotal;
                trackIndex = i+1;
            }
        }
        System.out.println("The lowest E was: " + trackETotal + " at " + trackIndex);
        System.out.println("The lowest E0 was: " + lowest00 + " at " + track00Index);


    }
    public static double getMSE(int x1, int x2, double v1,double v2,double b3, double w11, double w21,
                                double w12, double w22, double b1,double b2)
    {
        double y = XOR(x1, x2);
        double in_h1 = w11*x1 + w21*x2 + b1;
        double out_h1 = ReLU(in_h1);
        double in_h2 = w12*x1 + w22*x2 + b2;
        double out_h2 = ReLU(in_h2);
        double in_y = v1*out_h1 + v2*out_h2 + b3;
        double out_y = Sigmoid(in_y);
        double E = (y - out_y) * (y - out_y);
        return E;
    }
    public static double averageMSE(double[] MSE)
    {
        double total = 0;
        for (int i = 0; i < 4; i++)
        {
            total += MSE[i];
        }
        total /= 4;
        return total;
    }
    public static double XOR(int x1, int x2)
    {
        if ((x1 + x2) % 2 == 0) return 0;
        return 1;
    }
    public static double ReLU(double in)
    {
        if (in >= 0) return in;
        return 0;
    }
    public static double ReLUDiff(double in)
    {
        if (in >= 0) return 1;
        return 0;
    }
    public static double Sigmoid(double in)
    {
        return 1/(1+Math.pow(Math.E, -in));
    }

    public static double updateOutLayer(double weight, double out_y, double y, double constant)
    {
        double diff = 2 *(out_y-y) * out_y * (1-out_y) * constant;
        return weight - learning_rate * diff;
    }
    public static double updateHiddenLayer(double weight, double out_y, double y, double v, double relu, double constant)
    {
        double diff = 2*(out_y-y) * out_y * (1-out_y) * v * relu * constant;
        return weight - learning_rate * diff;
    }
    public static void xDecider(int[] x, int inputNum)
    {
        if (inputNum == 0)
        {
            x[0] = 0;
            x[1] = 0;
        }
        else if (inputNum == 1)
        {
            x[0] = 0;
            x[1] = 1;
        }
        else if (inputNum == 2)
        {
            x[0] = 1;
            x[1] = 0;
        }
        else
        {
            x[0] = 1;
            x[1] = 1;
        }
    }
    public static void printFeedForward(double y, double in_h1, double out_h1, double in_h2,
                                        double out_h2, double in_y, double out_y, double E)
    {
        System.out.println("Feedforward: " + "\n" +
                "y: " + y + "\n" +
                "in_h1: " + in_h1 + "\n" +
                "out_h1: " + out_h1 + "\n" +
                "in_h2: " + in_h2 + "\n" +
                "out_h2: " + out_h2 + "\n" +
                "in_y: " + in_y + "\n" +
                "out_y: " + out_y + "\n" +
                "E: " + E + "\n");
    }

    public static void printUpdatedWeights(double v1, double v2, double b3, double w11, double w21,
                                           double w12, double w22, double b1, double b2)
    {
        System.out.println("Updated weights: " + "\n" +
                "v1Plus: " + v1 + "\n" +
                "v2Plus: " + v2 + "\n" +
                "b3Plus: " + b3 + "\n" +
                "w11Plus: " + w11 + "\n" +
                "w21Plus: " + w21 + "\n" +
                "w12Plus: " + w12 + "\n" +
                "w22Plus: " + w22 + "\n" +
                "b1Plus: " + b1 + "\n" +
                "b2Plus: " + b2 + "\n");

    }
}

# K-Nearest Neighbors (KNN) from Scratch 
This project implements the K-Nearest Neighbors (KNN) algorithm from scratch for Classification (without scikit-learn) and applies it to the Diabetes Dataset.

The K-Nearest Neighbors (KNN) algorithm is a lazy learning algorithm that makes predictions based on the similarity of data points. Unlike other models, it does not learn explicit parameters during training. Instead, it stores all the training data and uses it directly when making predictions. **KNN is a Supervised learning algorithm which can be used for both Classification as well as Regression.**

Step-by-Step Process:
- Choose K → Select the number of nearest neighbors (e.g., K = 3 or 5).
- Compute Distance → For a test data point, calculate its distance to every point in the training dataset. In this project, we use Euclidean Distance.
- Find Nearest Neighbors → Sort all distances and pick the closest K neighbors.
- Majority Voting → For classification, the class most common among the K neighbors is assigned to the test point.
- Prediction Output → The predicted label is returned.


# Features 
**Custom KNN Classifier** - Built using Python and NumPy.

**Custom Euclidean Distance** - Function Measures the distance between two feature vector.

**Data Cleaning** -  Replace zero values Function that replaces zeros with column means.

**Feature Scaling** - Function that Standardize features using Z-score normalization (mean = 0, std = 1).

**Manual Train/Test Split (no sklearn)**.

**Custom Evaluation Metrics** - Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.

**Visualization** - Accuracy plotted against different values of K.

# Project Structure
```
 diabetes.csv              # Dataset file
 knn.py                    # Main Python script
 README.md                 # Project documentation
```
# How It Works
1. **Data Cleaning**

- Replaces invalid 0 values in Glucose, BloodPressure, SkinThickness, Insulin, and BMI with their column mean.

2. **Scaling**

- Standardizes features (Z-score normalization).

3. **KNN Classifier**

- Computes Euclidean distance between a test point and all training points.

- Finds the K nearest neighbors.

- Uses majority voting to predict the class.

4. **Model Evaluation**

- Custom functions to calculate:

      - Accuracy
      
      - Precision
      
      - Recall
      
      - F1-Score

      - Confusion Matrix

5. **Visualization**
   
- Plots model accuracy for different values of K.

# Example Output
- Console shows metrics for each K:
```
accuracy for k=1:0.6405228758169934
precision for k=1:0.5
recall for k=1:0.5454545454545454
f1 score for k=1:0.5217391304347826
Confusion for k=1:[[30 30]
 [25 68]]
accuracy for k=3:0.7320261437908496
precision for k=3:0.625
recall for k=3:0.6363636363636364
f1 score for k=3:0.6306306306306306
Confusion for k=3:[[35 21]
 [20 77]]
```
- Accuracy vs. K plot:
<img width="718" height="434" alt="image" src="https://github.com/user-attachments/assets/021c8059-604c-4818-844e-44a3f83bc33f" />

- Can Choose K value that gives best accuracy from the graph.

# How to Run
1. Clone the repository
```
git clone https://github.com/pramod-T/K-Nearest-Neighbors.git
```
2. Install requirements
```
pip install numpy pandas matplotlib
```
3. Run the script
```
python knn.py
```
# Results & Insights
- KNN performs reasonably well for this dataset.

- Accuracy varies with the choice of K.

- Larger K smoothens predictions but may underfit; smaller K may overfit.

# Future Improvements
- Experiment with different distance metrics (Cosine).

- Perform cross-validation instead of single train/test split.

- Extend to multi-class classification datasets.

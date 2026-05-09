from sklearn.datasets import load_wine, load_iris
from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

wine = load_wine()
iris = load_iris()

X_wine = wine.data
y_wine = wine.target

x_iris = iris.data
y_iris = iris.target


knn =  KNeighborsClassifier(n_neighbors=3)

svm = SVC(kernel='linear')

scoring = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']

def evaluate_model(model, x, y, dataset_name):
    scores = cross_validate(model, x, y, cv=10, scoring=scoring)

    print(f"\nResults for {model.__class__.__name__} on {dataset_name}")
    print("Accuracy :", scores['test_accuracy'].mean())
    print("Precision:", scores['test_precision_macro'].mean())
    print("Recall   :", scores['test_recall_macro'].mean())
    print("F1-Score :", scores['test_f1_macro'].mean())


# Test different k values for kNN
knn_values = [1, 3, 5, 7]

for k in knn_values:
    knn = KNeighborsClassifier(n_neighbors=k)

    evaluate_model(knn, X_wine, y_wine, f"Wine Dataset (k={k})")
    evaluate_model(knn, x_iris, y_iris, f"Iris Dataset (k={k})")

# Test different SVM kernels
svm_models = [
    SVC(kernel='linear'),
    SVC(kernel='rbf'),
    SVC(kernel='poly')
]

for svm in svm_models:
    evaluate_model(svm, X_wine, y_wine, f"Wine Dataset ({svm.kernel})")
    evaluate_model(svm, x_iris, y_iris, f"Iris Dataset ({svm.kernel})")


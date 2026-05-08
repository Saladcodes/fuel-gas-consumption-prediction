import numpy as np
import lime.lime_tabular
import matplotlib.pyplot as plt


def explain_model(model, X_train, instance_index=1):
    """
    Generating LIME explanation for a prediction.
    """

    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train),
        feature_names=X_train.columns.tolist(),
        class_names=['target'],
        mode='regression'
    )

    instance = X_train.iloc[instance_index].values
    num_features = X_train.shape[1]

    explanation = explainer.explain_instance(
        data_row=instance,
        predict_fn=model.predict,
        num_features=num_features
    )

    fig = explanation.as_pyplot_figure()
    plt.tight_layout()
    plt.savefig("reports/figures/lime_explanation.png")
    plt.close()

    print("Saved LIME explanation")
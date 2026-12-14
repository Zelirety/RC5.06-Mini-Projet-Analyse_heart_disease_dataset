import numpy as np

#fonction knn
def knn(data,labels,vect,nb_neighbors=5):
    dists = np.linalg.norm(data-vect,axis=1)

    label_found , nb_per_label= np.unique(labels.iloc[np.argsort(dists)][:nb_neighbors],return_counts=True)
    return label_found[np.argmax(nb_per_label)]
    ...
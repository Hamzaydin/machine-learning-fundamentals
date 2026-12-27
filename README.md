# Machine learning fundamentals

Small, focused notebooks on classification, clustering and neural networks.

## Bank marketing: who will open a deposit?

A Portuguese bank phoned 4,521 customers. Can we predict who says yes?

| Notebook | Method | Accuracy | Always "no" | Found customers who said yes |
| --- | --- | ---: | ---: | ---: |
| [mlp_grid_search](bank-marketing/mlp_grid_search.ipynb) | Neural network, 960 settings tried | **88.4%** | 87.7% | 15 of 167 |
| [knn](bank-marketing/knn.ipynb) | K-nearest neighbours | 86.9% | 87.6% | 7 of 112 |
| [naive_bayes](bank-marketing/naive_bayes.ipynb) | Bernoulli Naive Bayes | 86.7% | 87.6% | 15 of 112 |

The neural network used a 30% test set, the others 20%.

**Accuracy is misleading here.** Almost 9 out of 10 customers say no, so always answering "no" already scores about 88%. The confusion matrices show the real problem: the models find very few of the customers who say yes. Next steps would be to weight the classes, use the features I left out (such as account balance and month), and judge models by recall or F1 score.

## Clustering NBA players

[nba_player_clustering](nba-clustering/nba_player_clustering.ipynb) groups player seasons by games played, points, rebounds and assists.

| Method | Clusters | Silhouette score |
| --- | ---: | ---: |
| Spectral (Bayesian search) | 2 | 0.61 |
| Agglomerative (grid search) | 2 | 0.60 |
| K-Means | 10 | 0.34 |
| DBSCAN (Bayesian search) | chosen by the method | 0.23 |

The spectral and DBSCAN scores are cross-validation averages, the other two use all the data.

![Two clusters of NBA player seasons](images/nba_clusters.png)

The chart shows games played (horizontal) and points per game (vertical). The groups split almost only by games played, because that number has the widest range and I did not scale the features for these models. Scaling them first would be the next step.

## Iris flowers

| Notebook | Method | Test accuracy |
| --- | --- | ---: |
| [knn](iris/knn.ipynb) | K-nearest neighbours | 97.8% |
| [mlp](iris/mlp.ipynb) | Neural network with one hidden layer | 97.8% |
| [kmeans_elbow](iris/kmeans_elbow.ipynb) | K-Means elbow plot | not applicable |

The test set has 45 flowers, so 97.8% means one mistake.

## GRNN and PNN from scratch

[grnn_pnn_from_scratch](grnn-pnn/grnn_pnn_from_scratch.ipynb) implements a general regression and a probabilistic neural network using only NumPy, tried on a few example points.

## Run it

```bash
pip install -r requirements.txt
jupyter lab
```

All data is included and no GPU is needed.

## Data

- [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (Moro, Rita and Cortez, 2014) and [Iris](https://archive.ics.uci.edu/dataset/53/iris) from the UCI Machine Learning Repository, CC BY 4.0
- [NBA Players](https://www.kaggle.com/datasets/justinas/nba-players-data) from Kaggle

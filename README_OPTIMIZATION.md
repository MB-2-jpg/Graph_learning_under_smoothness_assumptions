# Optimisation des expériences réelles — TS-ML

## Installation

Extraire le contenu de cette archive à la racine du dépôt. Les quatre fichiers Python sont nouveaux : aucun fichier existant, dataset, notebook ni expérience artificielle n'est modifié.

Depuis PowerShell à la racine du dépôt :

```powershell
& 'C:\Python314\python.exe' -m pip install 'numba>=0.63' threadpoolctl
& 'C:\Python314\python.exe' run\real\validate_real_optimization.py --usps
```

La validation est ciblée : trois k-NN et quatre paramètres d'optimisation sur un échantillon MNIST, comparaison de deux warm starts, trois masques de propagation, spectre partiel, puis (avec --usps) chronométrage d'une seule résolution Kalofolias sur USPS. Les seuils de parité du warm start sont des critères de diagnostic choisis pour cette validation, pas des critères de l'article. La compilation JIT est incluse dans le premier appel de chaque solveur : ne pas comparer cette première durée à une durée après compilation.

Si la validation imprime `VALIDATION_OK`, lancer :

```powershell
& 'C:\Python314\python.exe' run\real\run_real_experiments_fast.py --workers 2
```

Si elle imprime `COLD_START_ONLY`, le warm start n'a pas satisfait les tests de parité provisoires. Ne pas lancer le mode warm start ; la version compilée reste utilisable avec `--cold-start`, sous réserve que les autres contrôles aient réussi.

En cas d'exception avant la fin de la validation, corriger la cause avant de lancer les 141 échantillons.

## Reprise

Le lanceur affiche son répertoire au démarrage (`experiments/real/experiment_fast_1` si le numéro est libre). Pour reprendre exactement cette campagne, sans recalcul des algorithmes déjà enregistrés :

```powershell
& 'C:\Python314\python.exe' run\real\run_real_experiments_fast.py --workers 2 --resume experiments\real\experiment_fast_1
```

Ajouter `--cold-start` également lors de la reprise si le lancement initial l'utilisait. Le manifeste contrôle les paramètres, les fichiers de données et de code, ainsi que les versions des dépendances. Les résultats d'un algorithme sont enregistrés atomiquement une fois son évaluation terminée ; une interruption au milieu d'un algorithme impose de reprendre cet algorithme, pas tous les précédents. Éviter de lancer deux commandes sur la même campagne simultanément.

## Fichiers

- `src/real/fast_numerics.py` : solveurs FBF compilés, sans fastmath ; même gamma et même arrêt relatif (et même contrôle de trace pour Dong). Le prox dual de Kalofolias est évalué par une formule algébriquement équivalente, plus stable en cas de cancellation.
- `src/real/fast_experiments.py` : warm start primal et dual par les derniers points proximaux, nouvel essai à froid après échec de convergence du warm start ; tri k-NN stable unique ; sélection des graphes par densité en ligne ; matrices et composantes creuses réutilisées pour chaque masque ; spectre partiel avec repli sur le spectre complet en cas de multiplicité au seuil ; 100 k-means ; checkpoints par algorithme ; diagnostics numériques d'optimalité à titre informatif.
- `run/real/run_real_experiments_fast.py` : lanceur Windows protégé par `__main__`, processus indépendants sur les échantillons, un thread de bibliothèques numériques par processus ; graines déterministes par échantillon et par algorithme, mêmes masques pour les trois algorithmes ; paramètres et provenance enregistrés.
- `run/real/validate_real_optimization.py` : contrôles ciblés avant campagne.

Les grilles actuelles de `src/real/grid_search.py`, les paramètres de `experiment_preparation.py`, les fichiers `dataset_1` et le fichier de configuration existant sont réutilisés. Ne pas lancer l'ancien `run_real_experiments.py` pour bénéficier de ces optimisations. La recherche adaptative de densités n'est pas activée : elle modifierait le protocole de recherche par rapport aux grilles fixes déjà choisies.

## Sorties et différences à documenter

Les résultats conservent les clés `dataset`, `sample`, `algorithm`, `parameter`, `target_density`, `density`, `numb_components`, `numb_isolated_nodes`, `miss_rate`, `unclassifiable_rate`, `clustering_error` (hors MNIST), `status`. Les nouveaux chemins de sortie sont `experiments/real/experiment_fast_N/results/<dataset>/<sample>.json`. Les checkpoints contiennent également les diagnostics de grille, durées et itérations. Comme dans le code précédent, un miss rate non défini peut être sérialisé par Python comme NaN ; il doit être traité comme une valeur manquante à l'analyse.

Le warm start peut changer l'approximation à tolérance non nulle ; la sélection de densité ne dépend toujours pas des labels. Le rejet des graphes Kalofolias à degrés non positifs (ou isolés après seuillage) est un garde-fou de cette implémentation. Les résidus de stationnarité et de degré/trace sont enregistrés, mais ne sont pas un nouveau critère d'arrêt ni une preuve d'optimalité. Les nouvelles graines facilitent la reproductibilité en parallèle, mais les masques ne sont pas nécessairement identiques à ceux des anciens essais. Le spectre partiel et les résolutions creuses peuvent modifier les arrondis et les décisions en cas d'égalité.

Le nombre d'évaluations de grille reste inchangé (17 625 candidats). L'accélération dépend de la machine, des paramètres et des nombres d'itérations ; elle ne garantit pas que la campagne entière soit courte. En cas de coût encore excessif, une calibration adaptative selon la densité pourra être envisagée et documentée séparément.

## Vérification réalisée hors du dépôt utilisateur

Les solveurs ont été comparés sur des distances synthétiques aux équations NumPy de référence reconstituées. Pour n=20 et n=200, mêmes itérations d'arrêt et écarts maximum absolus de l'ordre de 1e-15 ; pour n=1001, comparaison à budget fixe de 100 itérations, pas une résolution complète. Sur n=200 après compilation : environ 4,1x plus rapides pour les deux solveurs. Sur n=1001, environ 4,8x et 4,9x sur 100 itérations. Une intégration synthétique à 30 nœuds, avec modules auxiliaires simulés, a exécuté les trois familles et rechargé leurs checkpoints. La campagne et la compatibilité avec tous les fichiers actuels de ton dépôt Windows n'ont pas été vérifiées ici ; la validation locale fournie est indispensable.

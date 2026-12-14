# Diagnostic BDG2 — implications pour la détection d'anomalies

## 1. Données et précautions

100 compteurs électriques (20 par site : Bear, Fox, Hog, Rat, Robin), 8 736 créneaux horaires locaux, du 2 janvier au 31 décembre 2017 (52 semaines ISO). Les heures locales ne représentent pas nécessairement les mêmes instants physiques entre sites. La règle de sélection initiale des 100 compteurs n'est pas établie.

La comparaison à la source BDG2 nettoyée a identifié 1 690 cellules interpolées sur 873 600 (0,193 %), concernant 66 compteurs ; le plus long intervalle atteint 48 h. Le fichier `data/energy/data_interim/missing_mask.csv` du dépôt contient 1 pour une cellule initialement manquante dans la source nettoyée et 0 sinon. Une copie est fournie dans l'archive. Aligner ses lignes et ses colonnes avec les consommations avant usage. Ce masque n'est pas une vérité terrain des anomalies. Aucune suppression supplémentaire des anomalies, interpolation ou opération de débruitage n'a été effectuée dans notre diagnostic.

## 2. Résultats utiles et décisions à tester

| Constat descriptif | Implication opérationnelle |
|---|---|
| Les consommations moyennes diffèrent d'un facteur proche de 750. | Comparer les profils standardisés pour apprendre un graphe de similarité relative, plutôt que laisser les niveaux absolus dominer les distances. |
| ACF médiane : 0,795 à 24 h et 0,768 à 168 h. | Tenir compte de l'heure et du jour de semaine ; éviter les hypothèses d'indépendance des observations horaires. |
| Décomposition : 14,72 % de réduction moyenne de la somme des carrés pour la tendance, 33,88 % pour l'apport journalier et 13,58 % pour l'apport hebdomadaire ; R² moyen 62,18 %. | Comparer une approche sur consommations standardisées et une approche sur résidus désaisonnalisés, si le temps le permet. Les fractions sont descriptives, séquentielles et calculées sur l'année entière. |
| Corrélations moyennes intra/inter-sites : 0,459/0,317 sur les données originales ; 0,292/0,058 sur les résidus. | Les associations intrasites persistent davantage. Un graphe peut exploiter ces dépendances, mais ne pas imposer a priori l'absence de liens intersites. Ce sont des associations, non des relations causales. |
| ACP normée : 10 composantes expliquent 80,10 % de la variance originale, contre 59,40 % de celle des résidus (8 320 créneaux complets). | La structure commune est plus marquée avant décomposition ; une approche factorielle peut éventuellement servir de référence, sans obligation. |
| Distance RMS moyenne entre matrices de corrélation de blocs de quatre semaines : 0,228 avant et 0,308 après décomposition. | Vérifier le transfert du graphe entre périodes ; la désaisonnalisation ne garantit pas la stabilité des relations. Ce résultat ne réfute pas à lui seul un graphe fixe. |
| ADF/KPSS exploratoires sur moyennes journalières : 24/100 puis 83/100 compatibles ; la stationnarité horaire reste non établie. | Calibrer les seuils sur des données séparées, vérifier les fausses alertes selon les périodes ; ne pas supposer que les résidus sont un bruit blanc. |

## 3. Protocole conseillé (à adapter au détecteur existant)

1. Définir une séparation chronologique apprentissage / calibration / test avant de régler le détecteur. Apprendre les poids du graphe et estimer les paramètres du prétraitement sur l'apprentissage uniquement. Choisir les seuils et hyperparamètres sur la calibration, sans exploiter les scores de test.
2. Pour un graphe de profils relatifs, standardiser chaque compteur à partir de sa moyenne et de son écart-type d'apprentissage. Appliquer les mêmes paramètres aux périodes suivantes. Sur une grille commune de N observations et avec écart-type empirique de dénominateur N, la distance entre deux séries standardisées vérifie ||z_i-z_j||² = 2N(1-r_ij). Cette identité ne s'applique pas telle quelle à une matrice de corrélation calculée sur des masques différents par paire.
3. Comparer, si possible, la détection avec le même protocole sur séries standardisées et sur résidus d'une décomposition réestimée sur l'apprentissage. Ne pas utiliser directement `outputs/energy/decomposition/residuals.csv` comme entrée de test prospective : ces résidus proviennent d'un ajustement sur l'année complète.
4. Utiliser le masque pour identifier les valeurs reconstruites, éviter de les traiter comme mesures réellement observées dans les métriques et analyser séparément leur influence sur les scores. L'interpolation historique peut déjà utiliser des observations futures : une évaluation strictement prospective doit traiter ce point explicitement. Les fenêtres ou scores impliquant des voisins interpolés peuvent également être affectés.
5. Vérifier la régularité des signaux sur une période non utilisée pour apprendre le graphe (par exemple l'énergie de Dirichlet x(t)^T L x(t), avec L fixé). Un score élevé indique une irrégularité relative au graphe, pas nécessairement une anomalie réelle. Une anomalie commune à plusieurs voisins peut rester peu visible par ce score. Une référence temporelle simple permettrait de vérifier l'apport propre du graphe.
6. Si aucune vérité terrain indépendante n'est disponible, ne pas qualifier les pics détectés de vrais positifs. Une injection contrôlée d'anomalies dans des copies de test peut permettre une évaluation complémentaire ; préciser le scénario, la provenance des étiquettes et ses limites. Ne pas injecter sur les valeurs interpolées si l'objectif est de mesurer la détection sur observations réelles.

## 4. Figures transmises

| Fichier | Utilité |
|---|---|
| `descriptive_statistics.png` | Écarts d'échelle et variabilité relative. |
| `autocorrelation.png` | Dépendance temporelle, cycles de 24 h et 168 h. |
| `decomposition.png` | Exemples de profils attendus et d'écarts résiduels ; cinq compteurs illustratifs, pas une vérité terrain. |
| `explained_variance.png` | Hétérogénéité des contributions de la tendance et des cycles entre sites. |
| `block_statistics.png` | Variations locales de moyenne et dispersion ; échelles propres aux séries originales/résiduelles, à ne pas comparer comme amplitudes absolues. |
| `correlations.png` | Organisation relationnelle avant/après retrait des composantes déterministes. |
| `correlations_by_site.png` | Distribution des dépendances intra et intersites. |
| `correlation_stability.png` | Variation des dépendances entre périodes, pour motiver la validation d'un graphe fixe hors apprentissage. |

L'audit numérique a réussi sur l'environnement local. Ces résultats justifient des choix à évaluer, mais ne démontrent pas encore que les prétraitements ou le graphe améliorent la performance du détecteur. Les figures et statistiques ont été calculées pour un diagnostic descriptif sur l'ensemble de l'année ; elles ne constituent pas une évaluation hors échantillon.

---
title: "Simulation à événements discrets de la récupération des bagages dans un aéroport"
subtitle: "Rapport de projet"
author: "[TON NOM]"
university: "Université 8 Mai 1945 Guelma"
department: "Département d'informatique"
module: "Modélisation et simulation"
teacher: "Pr. M. N. Kouahla"
lang: fr
---

# Résumé {-}

Ce projet étudie l'attente des passagers devant le tapis à bagages d'un aéroport. Nous avons construit un modèle stochastique à événements discrets, de l'arrivée de l'avion à la sortie du dernier passager, puis nous avons comparé 10 scénarios avec 40 réplications chacun.

Le modèle est vérifié par un cas calculé à la main et par des automates finis qui rejouent chaque trace. Sa partie « contrôle des passeports » est validée par la théorie des files d'attente.

Les six conclusions principales sont les suivantes :

1. Passer de 3 à 5 agents de piste réduit l'attente moyenne au tapis de 0,44 min.
2. Décharger d'abord les bagages prioritaires fait gagner 3,56 min aux passagers prioritaires et coûte très peu aux autres.
3. Des chariots plus grands et plus nombreux ne changent pas l'attente moyenne.
4. Accélérer le contrôle des passeports allonge l'attente au tapis de 0,41 min, mais réduit le temps total de 1,82 min.
5. Un second tapis est utile quand deux vols arrivent à 6 min d'écart ou moins.
6. Le goulot est le déchargement de l'avion, pas la mise des bagages sur le tapis.

# Introduction

## Système, modèle et simulation

Un **système** est un ensemble d'éléments qui interagissent pour remplir une fonction. Ici, le système est la chaîne d'arrivée d'un vol : l'avion, les agents de piste, les chariots, le tapis, les guichets de passeport et les passagers. Sa fonction est de rendre à chaque passager ses bagages.

Un **modèle** est une représentation simplifiée du système, construite pour répondre à une question précise. Le nôtre garde ce qui influence l'attente (ressources, files, durées aléatoires) et ignore le reste, par exemple les boutiques ou la douane.

La **simulation** consiste à faire évoluer ce modèle dans le temps, sur ordinateur, et à mesurer ce qui se passe.

## Pourquoi simuler ?

Tester une nouvelle organisation dans un vrai aéroport coûte cher et gêne les passagers. La simulation permet d'essayer des scénarios sans risque, de répéter l'expérience autant de fois que nécessaire et de ne changer qu'un seul facteur à la fois.

Les méthodes mathématiques seules ne suffisent pas. Le contrôle des passeports est une file d'attente classique, mais le tapis ne l'est pas : un passager ne sort que lorsque **son** bagage et **lui-même** sont présents au même endroit. Cette synchronisation entre deux flux n'a pas de formule simple. C'est la raison principale du choix de la simulation.

## Démarche suivie

Le rapport suit les six étapes de la méthode de modélisation vue en cours : définition du problème, modèle conceptuel, formalisation mathématique, implémentation, vérification et validation, puis expérimentation et analyse. La méthode est itérative. Par exemple, les premiers essais ont montré que le contrôle des passeports dominait toutes les attentes : nous avons rééquilibré le scénario de référence et gardé l'ancien réglage comme scénario s8.

# Définition du problème

## Question de recherche

> Quels changements d'organisation (personnel, chariots, priorité, affectation des tapis, guichets de passeport) réduisent l'attente des passagers au tapis à bagages, et de combien ?

## Indicateurs de performance

*Tableau 1. Indicateurs mesurés à chaque simulation.*

| Indicateur | Définition |
|:-----------------------------------|:-----------------------------------------------------------------------------------|
| Attente au tapis | de l'arrivée du passager au tapis jusqu'à son dernier bagage |
| Part des attentes longues | passagers qui attendent plus de 5 min ou de 10 min au tapis |
| Attente au passeport | temps passé dans la file, avant le guichet |
| Temps total | de l'arrivée de l'avion à la sortie du passager |
| Premier et dernier bagage | instant où ils sont posés sur le tapis |
| Pic de foule | nombre maximal de passagers présents au même tapis |
| Blocage | temps pendant lequel des bagagistes attendent parce que le tapis est plein |
| Utilisation | part du temps où une ressource travaille |

Les cibles de référence sont un premier bagage en moins de 15 min et un dernier bagage en moins de 30 min après l'arrivée de l'avion. Ce sont des ordres de grandeur courants pour un avion moyen-courrier, et non des normes officielles.

# Modèle conceptuel

## Frontières, entrées, état et sorties

Le système commence à l'arrivée de l'avion au poste et se termine à la sortie du dernier passager. L'enregistrement, les départs et les correspondances sont hors du système.

- **Entrées :** les vols, le nombre de passagers et de bagages, les ressources (agents, chariots, bagagistes, guichets, tapis) et les lois des durées.
- **Variables d'état :** la longueur de la file au passeport, la position de chaque bagage (soute, chariot, tapis), le nombre de passagers qui attendent et les ressources occupées.
- **Sorties :** les indicateurs du tableau 1.

## Classification du système

*Tableau 2. Classification du système selon les critères du cours.*

| Critère | Classe | Justification |
|:-----------------------|:-----------------------|:-----------------------------------------------------------------------|
| Temps | Dynamique | l'état (files, bagages sur le tapis) change au cours du temps |
| Incertitude | Stochastique | le nombre de bagages et les durées sont aléatoires |
| Espace d'états | Discret | l'état change à des instants précis ; le mouvement continu du tapis est calculé par une formule |
| Frontières | Système ouvert | les vols entrent, les passagers sortent avec leurs bagages |

## Déroulement

La figure 1 montre les deux flux. Les bagages et les passagers partent du même avion, suivent deux chemins parallèles et se retrouvent au tapis. L'attente au tapis dépend donc de l'écart entre les deux flux, et pas seulement de la vitesse de l'un d'eux.

![Figure 1](figures/process_flow.png "62%")

*Figure 1. Les deux flux du système : les bagages (orange) et les passagers (bleu) se synchronisent au tapis (vert).*

## Automates finis

Chaque type d'entité est décrit par un automate fini : un ensemble d'états, un état initial, des états finaux et une table de transition. Certaines transitions ont une condition, écrite entre crochets. La figure 2 et la figure 3 montrent les deux automates principaux. Trois autres automates décrivent le chariot, le vol et le bagagiste.

![Figure 2](figures/fsm_passenger.png "44%")

*Figure 2. Automate fini du passager.*

![Figure 3](figures/fsm_bag.png "35%")

*Figure 3. Automate fini du bagage. Un bagage manqué reste sur le tapis et refait un tour.*

Ces automates servent aussi à vérifier le programme : chaque événement de chaque simulation doit être une transition autorisée.

## Réseau de Petri

Le réseau de Petri de la figure 4 décrit la synchronisation centrale. La transition « prendre » n'est franchissable que si un bagage est sur le tapis **et** que son propriétaire est présent. Les ressources sont des places dont les jetons sont pris puis rendus. Pour garder un graphe lisible, l'exemple contient un passager, 2 bagages et une seule place sur le tapis.

![Figure 4](figures/petri_net.png "100%")

*Figure 4. Réseau de Petri de la récupération des bagages, marquage initial. Cercles bleus : places du flux ; pointillés orange : ressources ; rectangles noirs : transitions.*

Le graphe des marquages accessibles (figure 5) contient 46 marquages et 87 arcs. Il permet de vérifier les propriétés du cours (tableau 3).

*Tableau 3. Propriétés du réseau de Petri.*

| Propriété | Résultat | Interprétation |
|:---------------------|:-------------------------|:-----------------------------------------------------------------------|
| Borné | oui | au plus 2 jetons par place ; le tapis ne dépasse jamais sa capacité |
| Blocage | seulement à la fin | le seul marquage mort est le marquage final |
| Quasi-vivant | oui | chaque transition peut être franchie au moins une fois |
| Vivant | non | normal : chaque bagage n'est traité qu'une fois |
| Réversible | non | normal : le marquage initial ne revient jamais |
| Invariants | 4 vérifiés | nombre de bagages, passager, places du tapis, chariots |

Le réseau n'est ni vivant ni réversible, et c'est normal : il décrit un processus qui se termine. Les bagages ne retournent pas dans l'avion.

![Figure 5](figures/petri_reachability.png "80%")

*Figure 5. Graphe des marquages accessibles. En bleu : le marquage initial ; en vert : le marquage final, seul marquage sans successeur.*

## Chaîne de Markov

Si les arrivées au contrôle des passeports suivent un processus de Poisson de taux $\lambda$ et si les services sont exponentiels de taux $\mu$, le nombre $k$ de passagers présents est une chaîne de Markov à temps continu de type naissance et mort. Les naissances ont le taux $\lambda$ et les décès le taux $\min(k, c)\,\mu$, où $c$ est le nombre de guichets (figure 6).

![Figure 6](figures/markov_chain.png "100%")

*Figure 6. Chaîne de Markov du contrôle des passeports. En orange : tous les guichets sont occupés et une file se forme.*

## File d'attente

Le contrôle des passeports est une file M/M/c dans la notation de Kendall, comme l'exemple de la banque vu en cours, avec ici $c$ = 6 guichets. Le tapis n'est pas une file classique : le « service » d'un passager dépend de l'arrivée d'un bagage précis.

# Formalisation mathématique

## Lois de probabilité

Le tableau 4 donne les paramètres du scénario de référence. Les durées sont en secondes. La colonne « Source » distingue les valeurs typiques du métier (T) et nos hypothèses (H). Aucune valeur n'a été mesurée dans un aéroport réel.

*Tableau 4. Paramètres du scénario de référence (T : valeur typique, H : hypothèse).*

| Paramètre | Valeur ou loi | Source |
|:-------------------------------------------------|:-----------------------------------------------------:|:-------------|
| Passagers | 160 | T |
| Bagages par passager | 0 : 25 % ; 1 : 55 % ; 2 : 20 % | H |
| Part de passagers prioritaires | 10 % | H |
| Débarquement | 18 passagers/min | T |
| Marche vers le passeport | normale, moyenne 300, écart-type 90, minimum 60 | H |
| Marche vers le tapis | triangulaire (60 ; 90 ; 150) | H |
| Saisie du bagage à chaque passage | 0,85 | H |
| Guichets de passeport | 6 | H |
| Contrôle d'un passeport | exponentielle, moyenne 45 | H |
| Ouverture de la soute | triangulaire (120 ; 180 ; 300) | T |
| Agents de piste | 3 | T |
| Déchargement d'un bagage | triangulaire (5 ; 8 ; 14) | H |
| Chariots | 3 | H |
| Bagages par chariot | 40 | T |
| Trajet vers la salle | triangulaire (180 ; 240 ; 360) | H |
| Retour à vide | triangulaire (150 ; 200 ; 300) | H |
| Bagagistes par tapis | 2 | H |
| Mise d'un bagage sur le tapis | triangulaire (3 ; 4 ; 6) | H |
| Longueur du tapis | 70 m | T |
| Vitesse du tapis | 0,45 m/s | T |
| Capacité du tapis | 120 bagages | H |

Les choix suivent la nature de chaque durée :

- **loi triangulaire** pour les tâches manuelles, dont on connaît un minimum, une valeur courante et un maximum ;
- **loi normale tronquée** pour la marche, qui varie autour d'une moyenne mais ne peut pas être trop courte ;
- **loi exponentielle** pour le contrôle des passeports, ce qui permet la comparaison avec la théorie M/M/c.

## Mouvement du tapis

Le tapis est une boucle de longueur $L$ = 70 m qui avance à la vitesse $v$ = 0,45 m/s. Un bagage posé à l'instant $t_0$ se trouve à l'instant $t$ à la position

$$x(t) = \big((t - t_0)\, v\big) \bmod L.$$

Un passager placé à la position $p$ verra passer ce bagage, après l'instant $t$, à

$$t' = t + \frac{(p - x(t)) \bmod L}{v}.$$

À chaque passage, le propriétaire saisit son bagage avec la probabilité 0,85. Sinon, le bagage refait un tour, soit 2,6 min. Ce calcul exact évite de simuler le mouvement continu du tapis : la simulation reste à événements discrets.

## Formules de la file M/M/c

Avec $a = \lambda / \mu$ et $\rho = a / c < 1$, la probabilité d'attendre est donnée par la formule d'Erlang C :

$$P(\text{attendre}) = \frac{\dfrac{a^c}{c!\,(1-\rho)}}{\displaystyle\sum_{k=0}^{c-1} \frac{a^k}{k!} + \frac{a^c}{c!\,(1-\rho)}}$$

On en déduit l'attente moyenne en file, le temps moyen dans le système et, par la loi de Little, les nombres moyens de clients :

$$W_q = \frac{P(\text{attendre})}{c\mu - \lambda}, \qquad W = W_q + \frac{1}{\mu}, \qquad L_q = \lambda W_q, \qquad L = \lambda W.$$

## Intervalles de confiance et comparaison

Pour $R$ réplications, l'intervalle de confiance à 95 % d'une moyenne utilise la loi de Student à $R-1$ degrés de liberté :

$$\bar{x} \pm t_{R-1;\,0{,}975}\, \frac{s}{\sqrt{R}}.$$

Pour comparer deux scénarios, nous appliquons cette formule aux **différences appariées** $d_r = x_r^{B} - x_r^{A}$, où les deux scénarios utilisent la même graine $r$.

# Implémentation

## Choix de l'outil

*Tableau 5. Comparaison de trois outils de simulation.*

| Critère | SimPy | Arena | AnyLogic |
|:-----------------------------|:-------------------------|:-------------------------|:------------------------------------|
| Type | bibliothèque Python | logiciel à blocs | logiciel multi-méthode |
| Licence | libre et gratuite | commerciale | commerciale, édition d'apprentissage gratuite |
| Construction du modèle | code | schéma de blocs | schémas et code Java |
| Animation | à programmer | intégrée | intégrée, en 2D et 3D |
| Statistiques | à programmer | intégrées | intégrées |
| Gestion de versions, tests | naturelle (texte) | difficile | partielle |

Nous avons choisi SimPy parce qu'il est gratuit, qu'il s'écrit en Python et que tout le modèle reste lisible dans le code. En contrepartie, il a fallu programmer nous-mêmes l'animation et les statistiques.

## Architecture

Le moteur de simulation écrit une **trace** : une ligne par événement, avec l'instant, l'entité et l'événement. Toutes les autres parties lisent cette trace. L'animation ne peut donc pas modifier les résultats, et chaque résultat peut être vérifié après coup. La figure 7 résume cette organisation.

![Figure 7](figures/architecture.png "100%")

*Figure 7. Architecture du logiciel. La trace est le seul lien entre le moteur et les autres modules.*

Les agents de piste, les chariots, les bagagistes et les guichets sont des ressources SimPy. Chaque entité (passager, chariot, bagage) est un processus. Si le tapis est plein, les bagagistes attendent qu'une place se libère.

## Animation et tableau de bord

L'animation rejoue une trace sur un plan de l'aéroport vu de dessus (figure 8). En haut, côté piste, les bagages sortent de l'avion et roulent jusqu'au mur ; en bas, dans le hall, ils arrivent sur le tapis où les passagers les attendent. La position de chaque bagage sur le tapis est exactement celle du modèle. Un mode à deux écrans compare deux scénarios sur la même horloge. Un tableau de bord permet de modifier les paramètres, de lancer les comparaisons et de parcourir les modèles formels.

![Figure 8](figures/viz_baseline_big.png "100%")

*Figure 8. Animation du scénario de référence au moment du pic de foule (graine 1). Les passagers qui attendent passent du jaune au rouge en 20 minutes ; ceux qui ont leurs bagages sont en vert, les autres en gris.*

## Nombres aléatoires

Le modèle utilise le générateur PCG64 de NumPy. Pour illustrer le cours, nous l'avons comparé à deux générateurs congruentiels linéaires : MINSTD, $x_{n+1} = 16807\, x_n \bmod (2^{31}-1)$, et RANDU, $x_{n+1} = 65539\, x_n \bmod 2^{31}$, connu pour ses défauts.

Même un bon générateur échoue à un test sur vingt au seuil de 5 %. Chaque test est donc répété sur 30 échantillons de 100 000 nombres, et un second test vérifie que les p-valeurs obtenues sont uniformes. Le générateur échoue si la p-valeur de ce second test, notée $p_2$, est inférieure à 0,01.

*Tableau 6. Tests des générateurs de nombres aléatoires.*

| Test | PCG64 | MINSTD | RANDU |
|:---------------------------------|:----------------------------|:----------------------------|:----------------------------|
| Khi-deux, uniformité | réussi ($p_2$ = 0,066) | réussi ($p_2$ = 0,029) | réussi ($p_2$ = 0,725) |
| Kolmogorov-Smirnov | réussi ($p_2$ = 0,642) | réussi ($p_2$ = 0,030) | réussi ($p_2$ = 0,489) |
| Suites (indépendance) | réussi ($p_2$ = 0,139) | réussi ($p_2$ = 0,122) | réussi ($p_2$ = 0,265) |
| Ljung-Box, autocorrélation | réussi ($p_2$ = 0,814) | réussi ($p_2$ = 0,207) | réussi ($p_2$ = 0,252) |
| Test sériel, paires | réussi ($p_2$ = 0,911) | réussi ($p_2$ = 0,489) | réussi ($p_2$ = 0,446) |
| Test sériel, triplets | réussi ($p_2$ = 0,369) | réussi ($p_2$ = 0,506) | **échec** ($p_2$ \< 0,001) |

Seul RANDU échoue, et seulement sur les triplets. La raison est visible sur la figure 9 : ses triplets consécutifs tombent tous sur 15 plans parallèles.

![Figure 9](figures/rng_planes.png "100%")

*Figure 9. Triplets consécutifs des trois générateurs. Les points de RANDU sont alignés sur des plans.*

Chaque source d'aléa (débarquement, marche, déchargement, service, etc.) possède son propre flux. Changer le nombre d'agents ne modifie donc pas les durées de marche tirées.

## Échantillonnage

Les lois exponentielle et triangulaire sont simulées par **inversion** de la fonction de répartition. Avec $U$ uniforme sur $[0, 1]$, la loi exponentielle de moyenne $m$ s'obtient par

$$x = -m \ln(1 - U).$$

Pour la loi triangulaire de minimum $a$, de mode $c$ et de maximum $b$ :

$$x = \begin{cases} a + \sqrt{U (b-a)(c-a)} & \text{si } U < \dfrac{c-a}{b-a}, \\[1ex] b - \sqrt{(1-U)(b-a)(b-c)} & \text{sinon.} \end{cases}$$

La loi normale tronquée est obtenue par **rejet** : on tire à nouveau tant que la valeur est hors des bornes. Le test de Kolmogorov-Smirnov accepte les cinq lois testées au seuil de 5 % (figure 10).

![Figure 10](figures/sampling_check.png "100%")

*Figure 10. Échantillons produits par le programme comparés aux densités théoriques.*

# Vérification et validation

La **vérification** répond à la question « le programme fait-il ce que dit le modèle ? ». La **validation** répond à la question « le modèle se comporte-t-il comme le système réel, ou comme une référence indépendante ? ».

## Vérification

**Cas déterministe.** Avec des durées constantes, deux passagers et un bagage chacun, toute la chronologie se calcule à la main. Les 25 valeurs vérifiées sur 25 sont exactement celles de la simulation.

**Invariants.** Sur 400 simulations contrôlées, 400 respectent toutes les règles : chaque bagage est pris une seule fois et par son propriétaire, chaque passager sort une seule fois, et le tapis ne dépasse jamais sa capacité.

**Automates finis.** Les traces contiennent 1 009 900 événements. Nous les avons tous rejoués dans les automates. Nombre d'entités rejetées : 0 sur 154 874.

**Loi de Little.** L'égalité $L = \lambda W$ est respectée à l'arrondi de l'ordinateur près (figure 11). Sur une simulation complète, cette égalité est toujours exacte. Elle ne prouve donc pas que le modèle est réaliste : elle montre que deux calculs indépendants du programme, un compteur dans le temps et une somme de durées individuelles, sont d'accord.

![Figure 11](figures/validation_little.png "100%")

*Figure 11. Loi de Little dans trois zones du système. Chaque point est une simulation.*

**Tests automatiques.** Une suite de tests accompagne le code et contrôle chaque module, de la lecture des paramètres à l'export des vidéos.

## Validation

**Formule d'Erlang C.** Un sous-modèle ne garde que le contrôle des passeports, avec des arrivées de Poisson. La théorie tombe dans l'intervalle de confiance de la simulation dans 15 cas sur 15 (tableau 7 et figure 12).

*Tableau 7. Contrôle des passeports : théorie M/M/c et simulation (moyenne ± demi-largeur de l'IC à 95 %).*

| $\rho$ | Grandeur | Théorie | Simulation | Dans l'IC |
|:--------:|:---------------------------------------------|:-----------------:|:---------------------------:|:----------------|
| 0,5 | Attente en file $W_q$ (s) | 1,487 | 1,469 ± 0,058 | oui |
| 0,5 | Temps dans le système $W$ (s) | 46,487 | 46,434 ± 0,140 | oui |
| 0,5 | Nombre en file $L_q$ | 0,099 | 0,098 ± 0,004 | oui |
| 0,5 | Nombre dans le système $L$ | 3,099 | 3,095 ± 0,014 | oui |
| 0,5 | Probabilité d'attendre | 0,099 | 0,099 ± 0,002 | oui |
| 0,7 | Attente en file $W_q$ (s) | 8,399 | 8,433 ± 0,301 | oui |
| 0,7 | Temps dans le système $W$ (s) | 53,399 | 53,398 ± 0,371 | oui |
| 0,7 | Nombre en file $L_q$ | 0,784 | 0,787 ± 0,029 | oui |
| 0,7 | Nombre dans le système $L$ | 4,984 | 4,984 ± 0,042 | oui |
| 0,7 | Probabilité d'attendre | 0,336 | 0,336 ± 0,005 | oui |
| 0,9 | Attente en file $W_q$ (s) | 55,509 | 54,044 ± 3,160 | oui |
| 0,9 | Temps dans le système $W$ (s) | 100,509 | 99,009 ± 3,223 | oui |
| 0,9 | Nombre en file $L_q$ | 6,661 | 6,487 ± 0,388 | oui |
| 0,9 | Nombre dans le système $L$ | 12,061 | 11,881 ± 0,402 | oui |
| 0,9 | Probabilité d'attendre | 0,740 | 0,738 ± 0,008 | oui |

![Figure 12](figures/validation_mmc.png "100%")

*Figure 12. Contrôle des passeports : théorie d'Erlang C (courbe) et simulation (points avec IC à 95 %).*

**Chaîne de Markov.** Nous avons résolu numériquement $\pi Q = 0$. La solution est égale à la formule théorique avec un écart inférieur à $10^{-13}$. La part du temps passée dans chaque état par la simulation est compatible avec cette loi pour 26 états sur 26 (figure 13).

![Figure 13](figures/markov_pi.png "88%")

*Figure 13. Loi stationnaire du nombre de passagers au contrôle des passeports.*

**Ordres de grandeur.** Dans le scénario de référence, le premier bagage arrive après 9,65 ± 0,27 min et le dernier après 18,83 ± 0,38 min. Ces valeurs respectent les cibles de référence dans 100 % des réplications.

Cette validation reste partielle : sans mesures réelles, nous ne pouvons pas comparer l'ensemble du modèle à un aéroport précis.

# Expérimentation et analyse

## Plan d'expérience

*Tableau 8. Scénarios étudiés.*

|  | Scénario | Changement par rapport à s0 | Type |
|:------|:-------------------------------|:------------------------------------------------------------|:------------------|
| s0 | Scénario de référence | aucun | référence |
| s1 | 5 agents de piste | agents de piste : 3 → 5 | levier |
| s2 | Chariots plus grands | chariots : 3 → 4 ; capacité : 40 → 60 | levier |
| s3 | Prioritaires d'abord | bagages prioritaires déchargés d'abord | levier |
| s4 | Un seul tapis | second vol (180 passagers) 3 min après, même tapis | contrainte |
| s5 | Deux tapis | comme s4, mais second vol sur un second tapis | contrainte |
| s6 | 8 guichets | guichets : 6 → 8 | levier |
| s7 | 2 guichets | guichets : 6 → 2 | contrainte |
| s8 | Passeport saturé | guichets : 6 → 4 ; service moyen : 45 → 75 s | contrainte |
| s9 | 3 bagagistes | bagagistes : 2 → 3 | levier |

Les scénarios de type **levier** sont des décisions que l'aéroport peut prendre : ils reçoivent un verdict. Les scénarios de type **contrainte** imposent plus de demande ou de moins bonnes conditions : leur effet est mesuré, mais sans verdict. Les scénarios s4 et s5 ont la même demande et sont comparés entre eux.

- **Simulation terminante :** chaque exécution commence avec un système vide et finit à la sortie du dernier passager. Il n'y a pas de période de chauffe.
- **Réplications :** 40 par scénario. La demi-largeur de l'intervalle de confiance de l'attente est alors inférieure à 5 % de la moyenne dans tous les scénarios.
- **Nombres aléatoires communs :** la réplication $r$ utilise la même graine partout. Les différences viennent donc du scénario et non du hasard.

**Règle de décision.** Une différence compte comme un résultat si elle est à la fois *statistiquement significative* (l'intervalle à 95 % est entièrement d'un côté de zéro) et *pratiquement significative* (au moins 15 s pour une attente). Avec des réplications appariées, on détecte des écarts d'une seconde, réels dans le modèle mais imperceptibles pour un passager.

## Résultats d'ensemble

Le tableau 9 et le tableau 10 donnent les moyennes et la demi-largeur de leur intervalle de confiance à 95 %.

*Tableau 9. Scénarios de type levier : moyenne ± demi-largeur de l'IC à 95 %.*

| Indicateur | s0 | s1 | s2 | s3 | s6 | s9 |
|:---------------------------------|:------------:|:------------:|:------------:|:------------:|:------------:|:------------:|
| Attente au tapis (min) | 3,71 ± 0,15 | 3,26 ± 0,14 | 3,71 ± 0,13 | 3,48 ± 0,15 | 4,12 ± 0,16 | 3,59 ± 0,15 |
| Attente au tapis, 95^e^ centile (min) | 10,17 ± 0,50 | 9,15 ± 0,54 | 9,82 ± 0,38 | 9,34 ± 0,47 | 10,60 ± 0,46 | 9,96 ± 0,50 |
| Attentes de plus de 10 min (%) | 5,8 ± 1,0 | 4,3 ± 0,9 | 5,3 ± 1,0 | 4,1 ± 0,8 | 6,9 ± 1,1 | 5,3 ± 1,0 |
| Attente au passeport (min) | 4,16 ± 0,28 | 4,16 ± 0,28 | 4,16 ± 0,28 | 4,16 ± 0,28 | 2,03 ± 0,20 | 4,16 ± 0,28 |
| Temps total (min) | 18,88 ± 0,31 | 18,55 ± 0,30 | 18,88 ± 0,31 | 18,71 ± 0,29 | 17,06 ± 0,24 | 18,79 ± 0,30 |
| Premier bagage (min) | 9,65 ± 0,27 | 8,82 ± 0,26 | 10,65 ± 0,28 | 9,65 ± 0,27 | 9,65 ± 0,27 | 9,65 ± 0,27 |
| Dernier bagage (min) | 18,83 ± 0,38 | 17,93 ± 0,38 | 17,24 ± 0,27 | 18,83 ± 0,38 | 18,83 ± 0,38 | 18,50 ± 0,39 |
| Blocage, tapis plein (min) | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 |
| Pic de foule (passagers) | 39,8 ± 2,2 | 34,0 ± 2,0 | 42,9 ± 2,2 | 36,2 ± 2,1 | 50,0 ± 2,4 | 38,5 ± 2,2 |

*Tableau 10. Scénarios de type contrainte : moyenne ± demi-largeur de l'IC à 95 %.*

| Indicateur | s0 | s4 | s5 | s7 | s8 |
|:---------------------------------|:---------------:|:---------------:|:---------------:|:---------------:|:---------------:|
| Attente au tapis (min) | 3,71 ± 0,15 | 4,94 ± 0,20 | 3,05 ± 0,08 | 2,67 ± 0,10 | 2,74 ± 0,10 |
| Attente au tapis, 95^e^ centile (min) | 10,17 ± 0,50 | 18,94 ± 0,95 | 9,42 ± 0,37 | 8,12 ± 0,50 | 8,36 ± 0,50 |
| Attentes de plus de 10 min (%) | 5,8 ± 1,0 | 15,4 ± 1,1 | 4,4 ± 0,5 | 3,1 ± 0,6 | 3,2 ± 0,7 |
| Attente au passeport (min) | 4,16 ± 0,28 | 13,59 ± 0,40 | 13,59 ± 0,40 | 23,24 ± 0,98 | 18,04 ± 0,78 |
| Temps total (min) | 18,88 ± 0,31 | 29,51 ± 0,51 | 28,09 ± 0,43 | 37,17 ± 0,99 | 32,53 ± 0,81 |
| Premier bagage (min) | 9,65 ± 0,27 | 9,39 ± 0,27 | 9,25 ± 0,25 | 9,65 ± 0,27 | 9,65 ± 0,27 |
| Dernier bagage (min) | 18,83 ± 0,38 | 33,03 ± 0,79 | 25,10 ± 1,04 | 21,06 ± 0,71 | 19,91 ± 0,47 |
| Blocage, tapis plein (min) | 0,00 | 16,99 ± 0,83 | 6,32 ± 1,21 | 2,62 ± 0,85 | 1,36 ± 0,52 |
| Pic de foule (passagers) | 39,8 ± 2,2 | 56,0 ± 2,5 | 33,0 ± 1,7 | 15,9 ± 1,2 | 18,0 ± 1,4 |

La figure 14 montre que la moyenne cache une longue queue : quelques passagers attendent beaucoup plus que les autres, surtout quand deux vols partagent un tapis (s4).

![Figure 14](figures/compare_wait_boxplots.png "100%")

*Figure 14. Attente au tapis de tous les passagers, toutes réplications confondues.*

Les différences appariées du tableau 11 et de la figure 15 servent de base aux conclusions.

*Tableau 11. Différences appariées et IC à 95 %, scénarios leviers et s5 − s4 (n. s. : non significatif ; < 15 s : significatif mais sous le seuil pratique).*

| Écart | Attente au tapis (min) | Temps total (min) | Dernier bagage (min) |
|:---------------|:---------------------------------:|:---------------------------------:|:---------------------------------:|
| s1 − s0 | −0,44 [−0,49 ; −0,40] mieux | −0,33 [−0,37 ; −0,30] mieux | −0,89 [−0,97 ; −0,82] mieux |
| s2 − s0 | −0,00 [−0,06 ; +0,06] n. s. | −0,00 [−0,05 ; +0,04] n. s. | −1,59 [−1,97 ; −1,20] mieux |
| s3 − s0 | −0,23 [−0,27 ; −0,19] \< 15 s | −0,17 [−0,20 ; −0,14] \< 15 s | +0,00 [−0,02 ; +0,02] n. s. |
| s6 − s0 | +0,41 [+0,37 ; +0,45] moins bien | −1,82 [−1,92 ; −1,73] mieux | +0,00 [+0,00 ; +0,00] n. s. |
| s9 − s0 | −0,12 [−0,14 ; −0,10] \< 15 s | −0,09 [−0,11 ; −0,07] \< 15 s | −0,32 [−0,37 ; −0,28] mieux |
| s5 − s4 | −1,88 [−2,04 ; −1,72] mieux | −1,42 [−1,55 ; −1,29] mieux | −7,93 [−8,60 ; −7,26] mieux |

![Figure 15](figures/compare_paired_policy.png "100%")

*Figure 15. Différences appariées et IC à 95 %. Un cercle vide signale un écart significatif mais inférieur à 15 s.*

## Conclusion 1 : plus d'agents de piste, avec un gain qui diminue

Passer de 3 à 5 agents change l'attente moyenne au tapis de −0,44 min (IC à 95 % : −0,49 à −0,40). La part des passagers qui attendent plus de 10 min change de −1,52 points (IC à 95 % : −1,90 à −1,15) et le dernier bagage arrive plus tôt : −0,89 min (IC à 95 % : −0,97 à −0,82).

Chaque agent supplémentaire aide moins que le précédent. À partir du 5^e^ agent, le gain par agent passe sous 15 s (tableau 12 et figure 16).

*Tableau 12. Attente au tapis selon le nombre d'agents de piste.*

| Agents | Attente au tapis | Écart avec la ligne précédente |
|:----------------------:|:-----------------------------:|:---------------------------------------------------------------:|
| 2 | 4,64 min ± 0,18 |  |
| 3 | 3,71 min ± 0,15 | −0,93 min (IC à 95 % : −1,00 à −0,87) |
| 4 | 3,40 min ± 0,14 | −0,31 min (IC à 95 % : −0,34 à −0,27) |
| 5 | 3,26 min ± 0,14 | −0,14 min (IC à 95 % : −0,16 à −0,11), \< 15 s |
| 6 | 3,17 min ± 0,13 | −0,10 min (IC à 95 % : −0,12 à −0,07), \< 15 s |

![Figure 16](figures/sweep_agents.png "95%")

*Figure 16. Effet du nombre d'agents de piste.*

## Conclusion 2 : la priorité est un bon compromis

Dans le scénario de référence, les passagers prioritaires attendent **plus longtemps** au tapis que les autres : 7,46 ± 0,47 min contre 3,32 ± 0,14 min. Ils sortent les premiers de l'avion, mais leurs bagages sont déchargés dans un ordre aléatoire.

Décharger d'abord leurs bagages (s3) change leur attente de −3,56 min (IC à 95 % : −3,89 à −3,24). L'effet sur les autres passagers est de +0,11 min (IC à 95 % : +0,08 à +0,14), en dessous du seuil de 15 s (figure 17).

![Figure 17](figures/priority_split.png "82%")

*Figure 17. Passagers prioritaires et non prioritaires, sans (s0) et avec (s3) déchargement prioritaire.*

## Conclusion 3 : les chariots déplacent le flux, pas la moyenne

Avec 4 chariots de 60 bagages au lieu de 3 chariots de 40, l'attente moyenne ne change pas de façon significative : −0,03 s (IC à 95 % : −3,57 à +3,51). Le premier bagage arrive plus tard (+1,00 min (IC à 95 % : +0,98 à +1,02)), car un grand chariot met plus de temps à se remplir. Le dernier arrive plus tôt (−1,59 min (IC à 95 % : −1,97 à −1,20)).

De petits chariots dégradent nettement l'attente. Au-delà de 40 bagages par chariot, l'effet reste inférieur à 15 s (tableau 13 et figure 18).

*Tableau 13. Attente au tapis selon la capacité des chariots.*

| Bagages par chariot | Attente au tapis | Écart avec la ligne précédente |
|:----------------------:|:-----------------------------:|:---------------------------------------------------------------:|
| 20 | 5,83 min ± 0,26 |  |
| 30 | 4,15 min ± 0,18 | −1,68 min (IC à 95 % : −1,82 à −1,54) |
| 40 | 3,71 min ± 0,15 | −0,44 min (IC à 95 % : −0,50 à −0,39) |
| 50 | 3,62 min ± 0,14 | −0,09 min (IC à 95 % : −0,14 à −0,03), \< 15 s |
| 60 | 3,71 min ± 0,13 | +0,09 min (IC à 95 % : +0,05 à +0,13), \< 15 s |

![Figure 18](figures/sweep_cart_capacity.png "95%")

*Figure 18. Effet de la capacité des chariots.*

## Conclusion 4 : le paradoxe du passeport

Passer de 6 à 8 guichets (s6) réduit bien l'attente au passeport : −2,13 min (IC à 95 % : −2,23 à −2,04). Mais l'attente au tapis **augmente** : +0,41 min (IC à 95 % : +0,37 à +0,45). Le pic de foule au tapis augmente aussi : +10,20 passagers (IC à 95 % : +9,43 à +10,97).

L'explication est simple : les passagers arrivent au tapis avant leurs bagages. Une partie du temps gagné au passeport est perdue devant le tapis. Le bilan reste positif, puisque le temps total change de −1,82 min (IC à 95 % : −1,92 à −1,73).

Le tableau 14 et la figure 19 montrent que cet effet est régulier, guichet après guichet. La figure 20 montre les deux scénarios au même instant.

*Tableau 14. Effet du nombre de guichets de passeport (moyenne ± demi-largeur de l'IC à 95 %).*

| Guichets | Attente au tapis (min) | Temps total (min) |
|:----------------------------------:|:----------------------------------------:|:----------------------------------------:|
| 2 | 2,67 ± 0,10 | 37,17 ± 0,99 |
| 3 | 2,93 ± 0,11 | 27,66 ± 0,64 |
| 4 | 3,20 ± 0,13 | 23,10 ± 0,47 |
| 5 | 3,46 ± 0,14 | 20,49 ± 0,37 |
| 6 | 3,71 ± 0,15 | 18,88 ± 0,31 |
| 7 | 3,92 ± 0,16 | 17,80 ± 0,27 |
| 8 | 4,12 ± 0,16 | 17,06 ± 0,24 |

![Figure 19](figures/sweep_booths.png "95%")

*Figure 19. Effet du nombre de guichets : l'attente au tapis monte, le temps total baisse.*

![Figure 20](figures/viz_compare_s0_s6.png "100%")

*Figure 20. Comparaison animée de s0 (A) et de s6 (B) au même instant, graine 1. Il s'agit d'une seule exécution, à titre d'illustration.*

## Conclusion 5 : quand ouvrir un second tapis ?

Pour deux vols séparés de 3 min, utiliser deux tapis (s5) au lieu d'un (s4) change l'attente de −1,88 min (IC à 95 % : −2,04 à −1,72). Le temps de blocage des bagagistes devant un tapis plein change de −10,68 min (IC à 95 % : −11,48 à −9,87).

**Règle :** ouvrir un second tapis quand les deux vols arrivent à 6 min d'écart ou moins. À 7 min, le cas est limite : le gain moyen est de 15 s, mais son intervalle de confiance passe de part et d'autre du seuil de 15 s. À partir de 8 min, un seul tapis suffit, car les bagages du premier vol sont partis avant l'arrivée de ceux du second (tableau 15 et figure 21). La figure 22 montre la différence entre un tapis saturé et deux tapis qui ne le sont pas.

*Tableau 15. Intérêt d'un second tapis selon l'écart entre les deux vols (IC à 95 % entre crochets).*

| Écart entre les vols (min) | Attente au tapis : s5 − s4 | Temps total : s5 − s4 | Verdict sur l'attente |
|:-----------------:|:---------------------------------:|:---------------------------------:|:------------------------------|
| 0 | −2,99 min [−3,19 ; −2,78] | −2,25 min [−2,41 ; −2,08] | deux tapis : mieux |
| 3 | −1,88 min [−2,04 ; −1,72] | −1,42 min [−1,55 ; −1,29] | deux tapis : mieux |
| 5 | −0,95 min [−1,11 ; −0,80] | −0,72 min [−0,84 ; −0,60] | deux tapis : mieux |
| 6 | −0,48 min [−0,57 ; −0,38] | −0,36 min [−0,43 ; −0,29] | deux tapis : mieux |
| 7 | −0,25 min [−0,33 ; −0,18] | −0,19 min [−0,25 ; −0,14] | cas limite, autour de 15 s |
| 8 | −0,11 min [−0,15 ; −0,07] | −0,09 min [−0,11 ; −0,06] | significatif, mais \< 15 s |
| 9 | −2,37 s [−3,47 ; −1,27] | −1,78 s [−2,62 ; −0,95] | significatif, mais \< 15 s |
| 10 | −0,97 s [−1,66 ; −0,29] | −0,74 s [−1,26 ; −0,22] | significatif, mais \< 15 s |
| 15 | +0,03 s [−0,11 ; +0,18] | +0,03 s [−0,08 ; +0,13] | pas d'écart significatif |

![Figure 21](figures/sweep_flight_gap.png "95%")

*Figure 21. Un ou deux tapis selon l'écart entre les deux vols.*

![Figure 22](figures/viz_compare_s4_s5.png "100%")

*Figure 22. Comparaison animée de s4 (A, un tapis) et de s5 (B, deux tapis) au même instant, graine 1. Il s'agit d'une seule exécution, à titre d'illustration.*

## Conclusion 6 : le goulot est le déchargement de l'avion

Les scénarios s1 et s9 ajoutent tous deux du personnel, mais à deux endroits différents. Deux agents de piste de plus (s1) changent l'attente de −0,44 min (IC à 95 % : −0,49 à −0,40). Un bagagiste de plus au tapis (s9) la change de −0,12 min (IC à 95 % : −0,14 à −0,10), soit moins de 15 s. Le tableau 16 explique pourquoi.

*Tableau 16. Occupation du personnel pendant sa période d'activité (moyenne ± demi-largeur de l'IC à 95 %).*

| Part du temps occupé | s0 | s1 | s9 |
|:----------------------------------------|:------------------------:|:------------------------:|:------------------------:|
| Agents de piste | 99,3 % ± 0,1 | 98,5 % ± 0,2 | 99,3 % ± 0,1 |
| Bagagistes | 59,7 % ± 1,6 | 60,1 % ± 1,8 | 41,3 % ± 1,2 |

Les bagagistes sont inactifs une grande partie du temps : ils attendent les chariots. En ajouter un augmente seulement leur temps d'inactivité. Les agents de piste, eux, travaillent sans interruption de l'ouverture de la soute à la fin du déchargement, et chaque bagage doit d'abord passer par eux.

# Conclusion

## Recommandations

Dans les conditions du modèle, nous recommandons à l'aéroport :

1. de renforcer d'abord l'équipe de piste, sans dépasser 4 agents, car le gain par agent devient ensuite imperceptible ;
2. de décharger en premier les bagages prioritaires ;
3. d'ouvrir un second tapis si deux vols arrivent à 6 min d'écart ou moins ;
4. de ne pas accélérer le contrôle des passeports sans prévoir plus de monde autour du tapis ;
5. de ne pas ajouter de bagagistes ni agrandir les chariots pour réduire l'attente moyenne.

## Limites

- **Paramètres non mesurés.** Plusieurs valeurs sont des hypothèses. Les différences entre scénarios sont plus fiables que les valeurs absolues.
- **Un seul type de situation.** Les conclusions concernent un ou deux vols moyen-courriers. Elles ne s'appliquent pas directement à un grand aéroport avec de nombreux vols simultanés.
- **Passagers indépendants.** Les familles et les groupes, qui se partagent la collecte des bagages, ne sont pas modélisés.
- **Ressources parfaites.** Il n'y a ni panne, ni pause, ni bagage perdu, et les chariots d'un vol ne servent pas à un autre.
- **Service exponentiel au passeport.** Cette loi permet la comparaison avec la théorie, mais un vrai contrôle a probablement une durée minimale.
- **Validation partielle.** Seule la partie passeport est comparée à une référence théorique indépendante.

## Perspectives

- Mesurer les durées dans un aéroport réel, puis ajuster les lois et valider le modèle complet.
- Simuler une journée entière avec un programme de vols et une affectation automatique des tapis.
- Ajouter le coût du personnel pour chercher le meilleur compromis entre coût et attente.
- Modéliser les groupes de passagers, les pannes et les bagages en correspondance.

# Reproduire les résultats {-}

Le code, les paramètres et les vidéos sont disponibles en ligne :

- code : <https://github.com/bslleen/BUSINESS-INTELIGENCE>
- vidéos : <https://github.com/bslleen/BUSINESS-INTELIGENCE/releases/tag/v0.7-videos>

La commande `baggage all` relance toutes les expériences et recrée les tableaux, les figures, les vidéos et ce rapport. Les résultats chiffrés du texte et des tableaux sont insérés automatiquement à partir des fichiers de résultats.

# Bibliographie {-}

1. M. N. Kouahla, *Modélisation et simulation*, support de cours, Université 8 Mai 1945 Guelma.
2. A. M. Law, *Simulation Modeling and Analysis*, 5^e^ édition, McGraw-Hill, 2015.
3. S. K. Park et K. W. Miller, « Random number generators: good ones are hard to find », *Communications of the ACM*, vol. 31, n^o^ 10, 1988, p. 1192-1201.
4. Documentation de SimPy, <https://simpy.readthedocs.io>.

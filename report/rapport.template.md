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

Ce projet étudie l'attente des passagers devant le tapis à bagages d'un aéroport. Nous avons construit un modèle stochastique à événements discrets, de l'arrivée de l'avion à la sortie du dernier passager, puis nous avons comparé {{nb_scenarios}} scénarios avec {{find findings | (\d+) replications per scenario}} réplications chacun.

Le modèle est vérifié par un cas calculé à la main et par des automates finis qui rejouent chaque trace. Sa partie « contrôle des passeports » est validée par la théorie des files d'attente.

Les six conclusions principales sont les suivantes :

1. Passer de {{param ramp.agents}} à {{param s1_more_agents ramp.agents}} agents de piste réduit l'attente moyenne au tapis de {{gain 1 | shortens the mean carousel wait}}.
2. Décharger d'abord les bagages prioritaires fait gagner {{gain 2 | Unloading priority bags first}} aux passagers prioritaires et coûte très peu aux autres.
3. Des chariots plus grands et plus nombreux ne changent pas l'attente moyenne.
4. Accélérer le contrôle des passeports allonge l'attente au tapis de {{gain 4 | Carousel wait:}}, mais réduit le temps total de {{gain 4 | Total time:}}.
5. Un second tapis est utile quand deux vols arrivent à {{find findings | two flights land (\d+) min apart or less}} min d'écart ou moins.
6. Le goulot est le déchargement de l'avion, pas la mise des bagages sur le tapis.

# Introduction

## Système, modèle et simulation

Un **système** est un ensemble d'éléments qui interagissent pour remplir une fonction. Ici, le système est la chaîne d'arrivée d'un vol : l'avion, les agents de piste, les chariots, le tapis, les guichets de passeport et les passagers. Sa fonction est de rendre à chaque passager ses bagages.

Un **modèle** est une représentation simplifiée du système, construite pour répondre à une question précise. Le nôtre garde ce qui influence l'attente (ressources, files, durées aléatoires) et ignore le reste, par exemple les boutiques ou la douane.

La **simulation** consiste à faire évoluer ce modèle dans le temps, sur ordinateur, et à mesurer ce qui se passe.

## Pourquoi simuler ?

Tester une nouvelle organisation dans un vrai aéroport coûte cher et gêne les passagers. La simulation permet d'essayer des scénarios sans risque, de répéter l'expérience autant de fois que nécessaire et de ne changer qu'un seul facteur à la fois.

Les méthodes mathématiques seules ne suffisent pas. Le contrôle des passeports est une file d'attente classique, mais le tapis ne l'est pas : un passager ne sort que lorsque **son** bagage et **lui-même** sont présents au même endroit. Cette synchronisation entre deux flux n'a pas de formule simple. C'est la raison principale du choix de la simulation.

## Démarche suivie

Le rapport suit les six étapes de la méthode de modélisation vue en cours : définition du problème, modèle conceptuel, formalisation mathématique, implémentation, vérification et validation, puis expérimentation et analyse. La méthode est itérative. Par exemple, les premiers essais ont montré que le contrôle des passeports dominait toutes les attentes : nous avons rééquilibré le scénario de référence et gardé l'ancien réglage comme scénario s8.

# Définition du problème

## Question de recherche

> Quels changements d'organisation (personnel, chariots, priorité, affectation des tapis, guichets de passeport) réduisent l'attente des passagers au tapis à bagages, et de combien ?

## Indicateurs de performance

{{table indicateurs}}

Les cibles de référence sont un premier bagage en moins de {{param targets.first_bag_min}} min et un dernier bagage en moins de {{param targets.last_bag_min}} min après l'arrivée de l'avion. Ce sont des ordres de grandeur courants pour un avion moyen-courrier, et non des normes officielles.

# Modèle conceptuel

## Frontières, entrées, état et sorties

Le système commence à l'arrivée de l'avion au poste et se termine à la sortie du dernier passager. L'enregistrement, les départs et les correspondances sont hors du système.

- **Entrées :** les vols, le nombre de passagers et de bagages, les ressources (agents, chariots, bagagistes, guichets, tapis) et les lois des durées.
- **Variables d'état :** la longueur de la file au passeport, la position de chaque bagage (soute, chariot, tapis), le nombre de passagers qui attendent et les ressources occupées.
- **Sorties :** les indicateurs du {{ref t:indicateurs}}.

## Classification du système

{{table classification}}

## Déroulement

La {{ref f:flux}} montre les deux flux. Les bagages et les passagers partent du même avion, suivent deux chemins parallèles et se retrouvent au tapis. L'attente au tapis dépend donc de l'écart entre les deux flux, et pas seulement de la vitesse de l'un d'eux.

{{figure f:flux | process_flow.png | 62% | Les deux flux du système : les bagages (orange) et les passagers (bleu) se synchronisent au tapis (vert).}}

## Automates finis

Chaque type d'entité est décrit par un automate fini : un ensemble d'états, un état initial, des états finaux et une table de transition. Certaines transitions ont une condition, écrite entre crochets. La {{ref f:fsm_pax}} et la {{ref f:fsm_bag}} montrent les deux automates principaux. Trois autres automates décrivent le chariot, le vol et le bagagiste.

{{figure f:fsm_pax | fsm_passenger.png | 44% | Automate fini du passager.}}

{{figure f:fsm_bag | fsm_bag.png | 35% | Automate fini du bagage. Un bagage manqué reste sur le tapis et refait un tour.}}

Ces automates servent aussi à vérifier le programme : chaque événement de chaque simulation doit être une transition autorisée.

## Réseau de Petri

Le réseau de Petri de la {{ref f:petri}} décrit la synchronisation centrale. La transition « prendre » n'est franchissable que si un bagage est sur le tapis **et** que son propriétaire est présent. Les ressources sont des places dont les jetons sont pris puis rendus. Pour garder un graphe lisible, l'exemple contient un passager, {{find formal | One passenger with (\d+) bags}} bagages et une seule place sur le tapis.

{{figure f:petri | petri_net.png | 100% | Réseau de Petri de la récupération des bagages, marquage initial. Cercles bleus : places du flux ; pointillés orange : ressources ; rectangles noirs : transitions.}}

Le graphe des marquages accessibles ({{ref f:marquages}}) contient {{find formal | \*\*(\d+) markings}} marquages et {{find formal | markings, (\d+) arcs}} arcs. Il permet de vérifier les propriétés du cours ({{ref t:petri}}).

{{table petri}}

Le réseau n'est ni vivant ni réversible, et c'est normal : il décrit un processus qui se termine. Les bagages ne retournent pas dans l'avion.

{{figure f:marquages | petri_reachability.png | 80% | Graphe des marquages accessibles. En bleu : le marquage initial ; en vert : le marquage final, seul marquage sans successeur.}}

## Chaîne de Markov

Si les arrivées au contrôle des passeports suivent un processus de Poisson de taux $\lambda$ et si les services sont exponentiels de taux $\mu$, le nombre $k$ de passagers présents est une chaîne de Markov à temps continu de type naissance et mort. Les naissances ont le taux $\lambda$ et les décès le taux $\min(k, c)\,\mu$, où $c$ est le nombre de guichets ({{ref f:markov}}).

{{figure f:markov | markov_chain.png | 100% | Chaîne de Markov du contrôle des passeports. En orange : tous les guichets sont occupés et une file se forme.}}

## File d'attente

Le contrôle des passeports est une file M/M/c dans la notation de Kendall, comme l'exemple de la banque vu en cours, avec ici $c$ = {{param passport.booths}} guichets. Le tapis n'est pas une file classique : le « service » d'un passager dépend de l'arrivée d'un bagage précis.

# Formalisation mathématique

## Lois de probabilité

Le {{ref t:lois}} donne les paramètres du scénario de référence. Les durées sont en secondes. La colonne « Source » distingue les valeurs typiques du métier (T) et nos hypothèses (H). Aucune valeur n'a été mesurée dans un aéroport réel.

{{table lois}}

Les choix suivent la nature de chaque durée :

- **loi triangulaire** pour les tâches manuelles, dont on connaît un minimum, une valeur courante et un maximum ;
- **loi normale tronquée** pour la marche, qui varie autour d'une moyenne mais ne peut pas être trop courte ;
- **loi exponentielle** pour le contrôle des passeports, ce qui permet la comparaison avec la théorie M/M/c.

## Mouvement du tapis

Le tapis est une boucle de longueur $L$ = {{param carousels.0.length_m}} m qui avance à la vitesse $v$ = {{param carousels.0.speed_mps}} m/s. Un bagage posé à l'instant $t_0$ se trouve à l'instant $t$ à la position

$$x(t) = \big((t - t_0)\, v\big) \bmod L.$$

Un passager placé à la position $p$ verra passer ce bagage, après l'instant $t$, à

$$t' = t + \frac{(p - x(t)) \bmod L}{v}.$$

À chaque passage, le propriétaire saisit son bagage avec la probabilité {{param passengers.grab_probability}}. Sinon, le bagage refait un tour, soit {{tour}} min. Ce calcul exact évite de simuler le mouvement continu du tapis : la simulation reste à événements discrets.

## Formules de la file M/M/c

Avec $a = \lambda / \mu$ et $\rho = a / c < 1$, la probabilité d'attendre est donnée par la formule d'Erlang C :

$$P(\text{attendre}) = \frac{\dfrac{a^c}{c!\,(1-\rho)}}{\displaystyle\sum_{k=0}^{c-1} \frac{a^k}{k!} + \frac{a^c}{c!\,(1-\rho)}}$$

On en déduit l'attente moyenne en file, le temps moyen dans le système et, par la loi de Little, les nombres moyens de clients :

$$W_q = \frac{P(\text{attendre})}{c\mu - \lambda}, \qquad W = W_q + \frac{1}{\mu}, \qquad L_q = \lambda W_q, \qquad L = \lambda W.$$

## Intervalles de confiance et comparaison

Pour $R$ réplications, l'intervalle de confiance à 95 % d'une moyenne utilise la loi de Student à $R-1$ degrés de liberté :

$$\bar{x} \pm t_{R-1;\,0{,}975}\, \frac{s}{\sqrt{R}}.$$

Pour comparer deux scénarios, nous appliquons cette formule aux **différences appariées** $d_r = x_r^{B} - x_r^{A}$, où les deux scénarios utilisent la même graine $r$.

# Implémentation

## Choix de l'outil

{{table outils}}

Nous avons choisi SimPy parce qu'il est gratuit, qu'il s'écrit en Python et que tout le modèle reste lisible dans le code. En contrepartie, il a fallu programmer nous-mêmes l'animation et les statistiques.

## Architecture

Le moteur de simulation écrit une **trace** : une ligne par événement, avec l'instant, l'entité et l'événement. Toutes les autres parties lisent cette trace. L'animation ne peut donc pas modifier les résultats, et chaque résultat peut être vérifié après coup. La {{ref f:archi}} résume cette organisation.

{{figure f:archi | architecture.png | 100% | Architecture du logiciel. La trace est le seul lien entre le moteur et les autres modules.}}

Les agents de piste, les chariots, les bagagistes et les guichets sont des ressources SimPy. Chaque entité (passager, chariot, bagage) est un processus. Si le tapis est plein, les bagagistes attendent qu'une place se libère.

## Animation et tableau de bord

L'animation rejoue une trace sur un plan de l'aéroport vu de dessus ({{ref f:anim}}). En haut, côté piste, les bagages sortent de l'avion et roulent jusqu'au mur ; en bas, dans le hall, ils arrivent sur le tapis où les passagers les attendent. La position de chaque bagage sur le tapis est exactement celle du modèle. Un mode à deux écrans compare deux scénarios sur la même horloge. Un tableau de bord permet de modifier les paramètres, de lancer les comparaisons et de parcourir les modèles formels.

{{figure f:anim | viz_baseline_big.png | 100% | Animation du scénario de référence au moment du pic de foule (graine 1). Les passagers qui attendent passent du jaune au rouge en 20 minutes ; ceux qui ont leurs bagages sont en vert, les autres en gris.}}

## Nombres aléatoires

Le modèle utilise le générateur PCG64 de NumPy. Pour illustrer le cours, nous l'avons comparé à deux générateurs congruentiels linéaires : MINSTD, $x_{n+1} = 16807\, x_n \bmod (2^{31}-1)$, et RANDU, $x_{n+1} = 65539\, x_n \bmod 2^{31}$, connu pour ses défauts.

Même un bon générateur échoue à un test sur vingt au seuil de 5 %. Chaque test est donc répété sur {{find rngtest | (\d+) independent samples}} échantillons de {{find rngtest | samples of n = (\d+) numbers}} nombres, et un second test vérifie que les p-valeurs obtenues sont uniformes. Le générateur échoue si la p-valeur de ce second test, notée $p_2$, est inférieure à 0,01.

{{table rng}}

Seul RANDU échoue, et seulement sur les triplets. La raison est visible sur la {{ref f:randu}} : ses triplets consécutifs tombent tous sur {{find rngtest | consecutive triples lie on (\d+) planes}} plans parallèles.

{{figure f:randu | rng_planes.png | 100% | Triplets consécutifs des trois générateurs. Les points de RANDU sont alignés sur des plans.}}

Chaque source d'aléa (débarquement, marche, déchargement, service, etc.) possède son propre flux. Changer le nombre d'agents ne modifie donc pas les durées de marche tirées.

## Échantillonnage

Les lois exponentielle et triangulaire sont simulées par **inversion** de la fonction de répartition. Avec $U$ uniforme sur $[0, 1]$, la loi exponentielle de moyenne $m$ s'obtient par

$$x = -m \ln(1 - U).$$

Pour la loi triangulaire de minimum $a$, de mode $c$ et de maximum $b$ :

$$x = \begin{cases} a + \sqrt{U (b-a)(c-a)} & \text{si } U < \dfrac{c-a}{b-a}, \\[1ex] b - \sqrt{(1-U)(b-a)(b-c)} & \text{sinon.} \end{cases}$$

La loi normale tronquée est obtenue par **rejet** : on tire à nouveau tant que la valeur est hors des bornes. Le test de Kolmogorov-Smirnov accepte les {{nb_lois}} lois testées au seuil de 5 % ({{ref f:echant}}).

{{figure f:echant | sampling_check.png | 100% | Échantillons produits par le programme comparés aux densités théoriques.}}

# Vérification et validation

La **vérification** répond à la question « le programme fait-il ce que dit le modèle ? ». La **validation** répond à la question « le modèle se comporte-t-il comme le système réel, ou comme une référence indépendante ? ».

## Vérification

**Cas déterministe.** Avec des durées constantes, deux passagers et un bagage chacun, toute la chronologie se calcule à la main. Les {{find validation | \*\*(\d+)/\d+ checks exact}} valeurs vérifiées sur {{find validation | \*\*\d+/(\d+) checks exact}} sont exactement celles de la simulation.

**Invariants.** Sur {{find validation | \*\*\d+/(\d+) runs pass every check}} simulations contrôlées, {{find validation | \*\*(\d+)/\d+ runs pass every check}} respectent toutes les règles : chaque bagage est pris une seule fois et par son propriétaire, chaque passager sort une seule fois, et le tapis ne dépasse jamais sa capacité.

**Automates finis.** Les traces contiennent {{find formal | (\d+) events replayed}} événements. Nous les avons tous rejoués dans les automates. Nombre d'entités rejetées : {{find formal | \*\*(\d+) rejected entities}} sur {{find formal | rejected entities out of (\d+)}}.

**Loi de Little.** L'égalité $L = \lambda W$ est respectée à l'arrondi de l'ordinateur près ({{ref f:little}}). Sur une simulation complète, cette égalité est toujours exacte. Elle ne prouve donc pas que le modèle est réaliste : elle montre que deux calculs indépendants du programme, un compteur dans le temps et une somme de durées individuelles, sont d'accord.

{{figure f:little | validation_little.png | 100% | Loi de Little dans trois zones du système. Chaque point est une simulation.}}

**Tests automatiques.** Une suite de tests accompagne le code et contrôle chaque module, de la lecture des paramètres à l'export des vidéos.

## Validation

**Formule d'Erlang C.** Un sous-modèle ne garde que le contrôle des passeports, avec des arrivées de Poisson. La théorie tombe dans l'intervalle de confiance de la simulation dans {{find validation | in \*\*(\d+) of \d+\*\* checks}} cas sur {{find validation | in \*\*\d+ of (\d+)\*\* checks}} ({{ref t:erlang}} et {{ref f:erlang}}).

{{table erlang}}

{{figure f:erlang | validation_mmc.png | 100% | Contrôle des passeports : théorie d'Erlang C (courbe) et simulation (points avec IC à 95 %).}}

**Chaîne de Markov.** Nous avons résolu numériquement $\pi Q = 0$. La solution est égale à la formule théorique avec un écart inférieur à {{markov_ecart}}. La part du temps passée dans chaque état par la simulation est compatible avec cette loi pour {{find formal | CI for \*\*(\d+) of \d+\*\* states}} états sur {{find formal | CI for \*\*\d+ of (\d+)\*\* states}} ({{ref f:pi}}).

{{figure f:pi | markov_pi.png | 88% | Loi stationnaire du nombre de passagers au contrôle des passeports.}}

**Ordres de grandeur.** Dans le scénario de référence, le premier bagage arrive après {{cell validation | reference target (min) | first bag | mean ± 95 % CI (min)}} min et le dernier après {{cell validation | reference target (min) | last bag | mean ± 95 % CI (min)}} min. Ces valeurs respectent les cibles de référence dans {{cell validation | reference target (min) | first bag | % of replications within}} des réplications.

Cette validation reste partielle : sans mesures réelles, nous ne pouvons pas comparer l'ensemble du modèle à un aéroport précis.

# Expérimentation et analyse

## Plan d'expérience

{{table scenarios}}

Les scénarios de type **levier** sont des décisions que l'aéroport peut prendre : ils reçoivent un verdict. Les scénarios de type **contrainte** imposent plus de demande ou de moins bonnes conditions : leur effet est mesuré, mais sans verdict. Les scénarios s4 et s5 ont la même demande et sont comparés entre eux.

- **Simulation terminante :** chaque exécution commence avec un système vide et finit à la sortie du dernier passager. Il n'y a pas de période de chauffe.
- **Réplications :** {{find findings | (\d+) replications per scenario}} par scénario. La demi-largeur de l'intervalle de confiance de l'attente est alors inférieure à 5 % de la moyenne dans tous les scénarios.
- **Nombres aléatoires communs :** la réplication $r$ utilise la même graine partout. Les différences viennent donc du scénario et non du hasard.

**Règle de décision.** Une différence compte comme un résultat si elle est à la fois *statistiquement significative* (l'intervalle à 95 % est entièrement d'un côté de zéro) et *pratiquement significative* (au moins 15 s pour une attente). Avec des réplications appariées, on détecte des écarts d'une seconde, réels dans le modèle mais imperceptibles pour un passager.

## Résultats d'ensemble

Le {{ref t:kpi_leviers}} et le {{ref t:kpi_contraintes}} donnent les moyennes et la demi-largeur de leur intervalle de confiance à 95 %.

{{table kpi_leviers}}

{{table kpi_contraintes}}

La {{ref f:boites}} montre que la moyenne cache une longue queue : quelques passagers attendent beaucoup plus que les autres, surtout quand deux vols partagent un tapis (s4).

{{figure f:boites | compare_wait_boxplots.png | 100% | Attente au tapis de tous les passagers, toutes réplications confondues.}}

Les différences appariées du {{ref t:ecarts}} et de la {{ref f:ecarts}} servent de base aux conclusions.

{{table ecarts}}

{{figure f:ecarts | compare_paired_policy.png | 100% | Différences appariées et IC à 95 %. Un cercle vide signale un écart significatif mais inférieur à 15 s.}}

## Conclusion 1 : plus d'agents de piste, avec un gain qui diminue

Passer de {{param ramp.agents}} à {{param s1_more_agents ramp.agents}} agents change l'attente moyenne au tapis de {{diff 1 | shortens the mean carousel wait}}. La part des passagers qui attendent plus de 10 min change de {{diff 1 | Passengers waiting > 10 min}} et le dernier bagage arrive plus tôt : {{diff 1 | Last bag on the belt}}.

Chaque agent supplémentaire aide moins que le précédent. À partir du {{find findings | from the (\d+)th agent on}}^e^ agent, le gain par agent passe sous 15 s ({{ref t:agents}} et {{ref f:agents}}).

{{table agents}}

{{figure f:agents | sweep_agents.png | 95% | Effet du nombre d'agents de piste.}}

## Conclusion 2 : la priorité est un bon compromis

Dans le scénario de référence, les passagers prioritaires attendent **plus longtemps** au tapis que les autres : {{cell comparison | Priority pax: carousel wait, mean (min) | s0 | Priority pax: carousel wait, mean (min)}} min contre {{cell comparison | Priority pax: carousel wait, mean (min) | s0 | Non-priority pax: carousel wait, mean (min)}} min. Ils sortent les premiers de l'avion, mais leurs bagages sont déchargés dans un ordre aléatoire.

Décharger d'abord leurs bagages (s3) change leur attente de {{diff 2 | Unloading priority bags first}}. L'effet sur les autres passagers est de {{diff2 2 | Unloading priority bags first}}, en dessous du seuil de 15 s ({{ref f:priorite}}).

{{figure f:priorite | priority_split.png | 82% | Passagers prioritaires et non prioritaires, sans (s0) et avec (s3) déchargement prioritaire.}}

## Conclusion 3 : les chariots déplacent le flux, pas la moyenne

Avec {{param s2_bigger_carts carts.count}} chariots de {{param s2_bigger_carts carts.capacity}} bagages au lieu de {{param carts.count}} chariots de {{param carts.capacity}}, l'attente moyenne ne change pas de façon significative : {{diff 3 | Bigger and more carts}}. Le premier bagage arrive plus tard ({{diff 3 | First bag}}), car un grand chariot met plus de temps à se remplir. Le dernier arrive plus tôt ({{diff 3 | Last bag}}).

De petits chariots dégradent nettement l'attente. Au-delà de {{find findings | beyond (\d+) bags per cart}} bagages par chariot, l'effet reste inférieur à 15 s ({{ref t:chariots}} et {{ref f:chariots}}).

{{table chariots}}

{{figure f:chariots | sweep_cart_capacity.png | 95% | Effet de la capacité des chariots.}}

## Conclusion 4 : le paradoxe du passeport

Passer de {{param passport.booths}} à {{param s6_fast_passport passport.booths}} guichets (s6) réduit bien l'attente au passeport : {{diff 4 | Passport wait}}. Mais l'attente au tapis **augmente** : {{diff 4 | Carousel wait:}}. Le pic de foule au tapis augmente aussi : {{diff 4 | Peak crowd}}.

L'explication est simple : les passagers arrivent au tapis avant leurs bagages. Une partie du temps gagné au passeport est perdue devant le tapis. Le bilan reste positif, puisque le temps total change de {{diff 4 | Total time:}}.

Le {{ref t:guichets}} et la {{ref f:guichets}} montrent que cet effet est régulier, guichet après guichet. La {{ref f:viz06}} montre les deux scénarios au même instant.

{{table guichets}}

{{figure f:guichets | sweep_booths.png | 95% | Effet du nombre de guichets : l'attente au tapis monte, le temps total baisse.}}

{{figure f:viz06 | viz_compare_s0_s6.png | 100% | Comparaison animée de s0 (A) et de s6 (B) au même instant, graine 1. Il s'agit d'une seule exécution, à titre d'illustration.}}

## Conclusion 5 : quand ouvrir un second tapis ?

Pour deux vols séparés de {{param s4_two_flights_same_belt flights.1.on_blocks_min}} min, utiliser deux tapis (s5) au lieu d'un (s4) change l'attente de {{diff 5 | Carousel wait:}}. Le temps de blocage des bagagistes devant un tapis plein change de {{diff 5 | Belt-full blocking}}.

**Règle :** ouvrir un second tapis quand les deux vols arrivent à {{find findings | two flights land (\d+) min apart or less}} min d'écart ou moins. À {{find findings | At (\d+) min the gain is}} min, le cas est limite : le gain moyen est de {{find findings | min the gain is (\d+) s}} s, mais son intervalle de confiance passe de part et d'autre du seuil de 15 s. À partir de {{find findings | From (\d+) min apart the gain}} min, un seul tapis suffit, car les bagages du premier vol sont partis avant l'arrivée de ceux du second ({{ref t:ecart_vols}} et {{ref f:ecart_vols}}). La {{ref f:viz45}} montre la différence entre un tapis saturé et deux tapis qui ne le sont pas.

{{table ecart_vols}}

{{figure f:ecart_vols | sweep_flight_gap.png | 95% | Un ou deux tapis selon l'écart entre les deux vols.}}

{{figure f:viz45 | viz_compare_s4_s5.png | 100% | Comparaison animée de s4 (A, un tapis) et de s5 (B, deux tapis) au même instant, graine 1. Il s'agit d'une seule exécution, à titre d'illustration.}}

## Conclusion 6 : le goulot est le déchargement de l'avion

Les scénarios s1 et s9 ajoutent tous deux du personnel, mais à deux endroits différents. Deux agents de piste de plus (s1) changent l'attente de {{diff 6 | More ramp agents (s1)}}. Un bagagiste de plus au tapis (s9) la change de {{diff 6 | One more loader (s9)}}, soit moins de 15 s. Le {{ref t:utilisation}} explique pourquoi.

{{table utilisation}}

Les bagagistes sont inactifs une grande partie du temps : ils attendent les chariots. En ajouter un augmente seulement leur temps d'inactivité. Les agents de piste, eux, travaillent sans interruption de l'ouverture de la soute à la fin du déchargement, et chaque bagage doit d'abord passer par eux.

# Conclusion

## Recommandations

Dans les conditions du modèle, nous recommandons à l'aéroport :

1. de renforcer d'abord l'équipe de piste, sans dépasser {{agents_utiles}} agents, car le gain par agent devient ensuite imperceptible ;
2. de décharger en premier les bagages prioritaires ;
3. d'ouvrir un second tapis si deux vols arrivent à {{find findings | two flights land (\d+) min apart or less}} min d'écart ou moins ;
4. de ne pas accélérer le contrôle des passeports sans prévoir plus de monde autour du tapis ;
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

Le code, les paramètres et les vidéos sont disponibles en ligne :

- code : <https://github.com/bslleen/BUSINESS-INTELIGENCE>
- vidéos : <https://github.com/bslleen/BUSINESS-INTELIGENCE/releases/tag/v0.7-videos>

La commande `baggage all` relance toutes les expériences et recrée les tableaux, les figures, les vidéos et ce rapport. Les résultats chiffrés du texte et des tableaux sont insérés automatiquement à partir des fichiers de résultats.

# Bibliographie {-}

1. M. N. Kouahla, *Modélisation et simulation*, support de cours, Université 8 Mai 1945 Guelma.
2. A. M. Law, *Simulation Modeling and Analysis*, 5^e^ édition, McGraw-Hill, 2015.
3. S. K. Park et K. W. Miller, « Random number generators: good ones are hard to find », *Communications of the ACM*, vol. 31, n^o^ 10, 1988, p. 1192-1201.
4. Documentation de SimPy, <https://simpy.readthedocs.io>.

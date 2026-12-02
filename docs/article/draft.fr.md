<!--
Traduction de travail de draft.md, pour relecture uniquement. L'article est publié en anglais : draft.md fait foi.
Règles d'écriture : présenter chaque acteur et chaque notion avant de s'en servir ; toujours nommer le modèle ET le mode
(original ou modifié ; réflexion activée ou désactivée) ; aucun raccourci propre au projet.
-->

# Attiser les étincelles de la programmation dans l'espace des poids

**WSP-Harness, un harnais ouvert pour les agents qui modifient des poids : même modèle d'agent, même budget de passes, et Qwen3.5-0.8B modifié passe de 13–15 % à 32–42 % sur MATH-500**

💻 [Code](https://github.com/jpacifico/wsp-harness) | 🤗 [Modèle](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B)

## En bref

Certains agents d'IA savent désormais corriger un défaut d'un autre modèle en lisant ses poids et en modifiant quelques-uns à la main, sans aucun entraînement. C'est la **programmation dans l'espace des poids** (*weight-space programming*). L'agent ne peut faire tourner le modèle que par lots, en nombre limité, appelés *passes*.

En novembre 2026, une étude du MIT CSAIL a montré que c'était possible. Avec un premier budget de 10 passes, le modèle GPT-6 Astra, utilisé comme agent via la CLI Codex d'OpenAI, a fait passer le modèle modifié d'environ 8 % à 12,3 % sur des problèmes de mathématiques de compétition (MATH-500). Cinq jours plus tard, un rapport de Keyvan.ai a repris la même tâche, à budget égal, avec un agent animé par Claude Mythos 5.1 d'Anthropic : le modèle modifié a atteint 32,5 %. Les deux études ont ensuite accordé davantage de passes à leur agent, pour atteindre 48,1 % en 50 passes (MIT CSAIL) et 58,7 % en 18 passes avec un objectif fixé par l'expérimentateur (Keyvan.ai).

**Dans cet article, nous nous concentrons sur le budget de 10 passes : c'est le seul budget de passes commun à toutes les expériences publiées, ce qui en fait un point de référence utile pour comparer.** Nous avons construit un harnais ouvert pour mener et mesurer ce type d'expériences selon des règles strictes, et nous avons réévalué selon notre protocole les modifications publiées de Mythos. Nous avons ensuite repris Astra, dont le résultat était le moins bon, dans sa version actuelle (GPT-6.2), et nous avons donné à l'agent qu'il anime un nouvel outil d'analyse, `wsp branches`, qui montre où le modèle hésite entre deux mots et quels blocs du réseau font pencher la balance. Avec les outils de départ du harnais, le modèle modifié par cet agent atteint 13 et 15 % (deux sessions), proche du résultat de GPT-6 Astra dans l'étude du MIT CSAIL. Avec le harnais complet (les outils de départ plus `wsp branches`), il atteint 32 et 42 % (deux sessions) : autant ou mieux que la modification publiée de Mythos, à budget égal.

Cet article explique le cadre, l'outil, les résultats et leurs limites.

## Les résultats clés en un coup d'œil

![Réussite de Qwen3.5-0.8B sur MATH-500, réflexion activée, après 10 passes de modification des poids : modèle original 8,5 % ; GPT-6 Astra (MIT CSAIL, chiffre publié) 12,3 % ; GPT-6.2 Astra avec les outils de base du harnais 15,0 % (une session avec les outils étendus : 13,1 %) ; Claude Mythos 5.1 (modification de K. Hardani, Keyvan.ai) 30,9 % ; GPT-6.2 Astra avec le harnais complet 42,0 % (meilleure de deux sessions ; l'autre a atteint 32,2 %)](figures/math500_accuracy.png)

Chaque score de cet article est celui du modèle étudié, Qwen3.5-0.8B : original, ou modifié par un agent animé par l'un de trois modèles de langage (GPT-6 Astra, GPT-6.2 Astra ou Claude Mythos 5.1). Sauf mention contraire, les chiffres portent sur MATH-500 réflexion activée, avec 1 000 réponses par modèle, et chaque comparaison au sein de notre protocole est faite sur les mêmes questions, réponse par réponse. Les scores publiés sont signalés comme tels. L'*erreur type* mesure l'incertitude d'un score due au choix des questions et des tirages ; un écart supérieur à environ deux erreurs types a très peu de chances de venir de cette seule source. Elle ne dit rien de la variation d'une session d'agent à l'autre, que deux sessions par condition ne permettent d'estimer que grossièrement.

1. **Le harnais complet change le résultat.** Les quatre comparaisons vont toutes dans le même sens : chaque session avec le harnais complet bat chaque session avec les outils de départ, de 17 à 29 points (**+23 points** en moyenne). La moins bonne session avec le harnais complet (32,2 %) fait plus du double de la meilleure session avec les outils de départ (15,0 %). Dans chaque comparaison, l'écart dépasse de loin le bruit d'une question à l'autre (11 à 17 erreurs types) ; avec deux sessions par condition, c'est la variation d'une session à l'autre (9,8 points avec le harnais complet) qui est la plus grande incertitude.
2. **Avec le harnais complet, la réparation d'Astra égale ou dépasse la réparation publiée de Mythos, à budget égal.** Modifié par les deux sessions d'Astra, le modèle atteint 32,2 % et 42,0 %, contre 30,9 % pour la modification publiée de Claude Mythos 5.1 à 10 passes, réévaluée selon notre protocole. La moins bonne session ne peut pas en être départagée (+1,3 point, erreur type 1,4) ; la meilleure a 11,1 points d'avance (erreur type 1,5). Cela compare des modifications précises, pas les deux modèles derrière les agents.
3. **La réparation se retrouve sur un autre test.** Sur les problèmes de test de GSM8K (l'agent s'est exercé sur les problèmes d'entraînement de GSM8K, jamais sur ceux-ci), le modèle modifié lors de la session 1 passe de 14,7 % à 69,3 % (+54,7 points, erreur type 3,0). Il fait alors mieux réflexion activée que le modèle original réflexion désactivée (+13,3 points, erreur type 3,2) : sur GSM8K, la réflexion devient un avantage au lieu d'un handicap. Sur MATH-500, ce n'est pas encore le cas : 42,0 % réflexion activée, contre 46,0 % pour le modèle original réflexion désactivée.
4. **L'agent trouve le bon mécanisme sans qu'on le lui indique.** Dans les deux sessions, il a relié les boucles au fait que le modèle repart sur le mot « Wait », et il a agi dessus. Une réserve : l'aide intégrée de l'outil citait « Wait » comme exemple de mot (section 10). La première étape de sa réparation donne à elle seule 36,2 %, proche des 36,1 % d'une modification que nous avons construite nous-mêmes à partir de la sortie de l'outil.
5. **Les contrôles vont dans le sens du mécanisme.** Retirer une direction aléatoire de même taille des trois mêmes couches ne fait rien (8,0 %, contre 8,5 % pour l'original), ce qui désigne la direction de « Wait » elle-même. Les benchmarks de connaissances et de raisonnement généraux (ARC-Challenge, HellaSwag, WinoGrande, MMLU) ne montrent aucun changement mesurable.
6. **Les limites, dites d'emblée.** Un seul modèle et une seule tâche ; deux sessions par condition, qui diffèrent de 9,8 points avec le harnais complet, et deux sessions de référence avec des outils de départ différents ; un outil conçu en connaissant la réparation publiée de Mythos, avec un indice resté dans son aide ; et un probable petit coût (1,5 à 5 points, non significatif à lui seul) quand le modèle modifié est utilisé réflexion désactivée.

## 1. Le cadre

### 1.1 Modifier les poids plutôt qu'entraîner

Le comportement d'un modèle de langage est fixé par ses poids, appris pendant l'entraînement. Quand un modèle a un défaut, la correction habituelle est d'entraîner encore : on lui montre des exemples du bon comportement, et la descente de gradient ajuste un peu tous les poids, pas à pas.

La *programmation dans l'espace des poids* procède autrement. On donne à un agent d'IA l'accès aux poids d'un modèle et des outils pour le faire tourner. L'agent :

1. observe le défaut ;
2. cherche à l'intérieur du réseau quelle partie le produit ;
3. écrit une modification petite et explicite de quelques matrices de poids, en quelques lignes de code Python.

Dans le cadre étudié ici, il n'y a ni entraînement par gradient, ni boucle automatique d'ajustement des poids : les exemples servent à diagnostiquer et à évaluer, pas à entraîner. La modification touche quelques matrices de poids, quelques pour cent des poids au plus. Elle peut être lue, vérifiée et annulée. C'est plus proche de la chirurgie que du réentraînement.

La programmation dans l'espace des poids n'exclut pas les gradients en tant que tels. Comme l'étude du MIT CSAIL présentée plus bas, nous les interdisons ici, pour isoler ce qu'un agent peut faire à partir des seuls poids.

Une modification courante consiste à retirer une *direction*. À l'intérieur du réseau, chaque mot en cours de traitement est représenté par un vecteur, que chaque couche lit et complète. Certains comportements correspondent à une direction de cet espace. Si l'on modifie la matrice de sortie d'une couche pour qu'elle ne puisse plus écrire selon cette direction, la couche ne peut plus pousser directement le modèle vers ce comportement (les autres couches le peuvent encore). En équation, pour une direction unitaire *u* et une matrice de sortie *W*, la modification est W' = W − u (uᵀW).

### 1.2 L'étude du MIT CSAIL et son cas d'essai

Dans *Sparks of Weight-Space Programming* (Takehi, Teoh, Zhang et Khattab, MIT CSAIL, 2 novembre 2026), les auteurs ont confié ce travail à GPT-6 Astra, un grand modèle de langage d'OpenAI, utilisé comme agent : via la CLI Codex d'OpenAI, il écrivait du code Python que les auteurs exécutaient dans un bac à sable, tour après tour. Deux sortes d'IA apparaissent donc dans cet article : l'**agent**, un modèle de langage placé dans un harnais qui lui permet d'agir, qui fait la réparation ; et le **modèle** que l'on modifie. Pour faire court, nous désignons ensuite chaque agent par le nom de son modèle (« Astra », « Mythos »). L'un de leurs cas d'essai est devenu un point de référence.

- **Le modèle à modifier : Qwen3.5-0.8B**, un petit modèle ouvert (0,8 milliard de paramètres) de l'équipe Qwen d'Alibaba.
- **Ses deux modes.** Comme beaucoup de modèles récents, il peut répondre de deux façons :
  - *réflexion activée* : le modèle écrit d'abord son raisonnement (entre les balises `<think>` et `</think>`), puis donne sa réponse ;
  - *réflexion désactivée* : il répond directement.
- **Le défaut.** Sur des problèmes de maths de compétition, réflexion activée, le raisonnement du modèle tourne en rond. Il revérifie sans cesse les mêmes étapes (« Wait, let me check again… ») jusqu'à atteindre la limite de longueur, sans jamais donner de réponse. Les réponses qui se terminent sont presque toujours justes.
- **Le test.** MATH-500, un ensemble standard de 500 problèmes de maths de compétition. Le modèle original en résout environ 8 %, réflexion activée.
- **Le budget.** L'agent ne peut faire tourner le modèle que par lots, en nombre limité, appelés *passes* : une passe vaut soit jusqu'à 512 réponses générées, soit jusqu'à 1 024 textes existants lus par le modèle sans rien générer (on parle de *teacher forcing* : c'est utile pour mesurer ce que le modèle aurait prédit à chaque mot). Lire les poids et analyser des sorties déjà produites est gratuit. Le budget de référence est de **10 passes**.

Avec 10 passes, GPT-6 Astra a fait passer le score de 7,9 % à 12,3 %.

### 1.3 Claude Mythos 5.1 : une bien meilleure réparation

Le 7 novembre 2026, Keyvan Hardani (Keyvan.ai) a publié sur Zenodo un rapport ([doi:10.5281/zenodo.24036187](https://doi.org/10.5281/zenodo.24036187)) dans lequel un agent animé par **Claude Mythos 5.1**, un modèle d'Anthropic, réalisait la même tâche dans le harnais propre au rapport.

- **Avec 10 passes, la réparation de Mythos a porté le modèle à 32,5 %**, plus de 2,5 fois le résultat de GPT-6 Astra. Sa réparation était minuscule. Mythos a remarqué que les boucles repartent sur le mot « Wait », celui que le modèle écrit quand il commence à revérifier son raisonnement. Il a retiré trois directions liées à ce mot de la sortie d'attention de trois couches du réseau (couches 15, 19 et 23).
- **Avec 8 passes de plus (18 au total), il a atteint 58,7 %.** Pour cette deuxième étape, l'expérimentateur avait donné un objectif précis à l'agent : construire un petit circuit qui détecte la répétition et termine le raisonnement.

### 1.4 La question

Pourquoi un agent a-t-il trouvé la bonne réparation et pas l'autre ? Est-ce seulement parce que le modèle derrière l'agent est plus capable, ou l'environnement compte-t-il aussi : les outils, les règles, la façon de mesurer ? Ce pourrait aussi être la variation ordinaire d'une session à l'autre.

Dans la réponse aux commentaires qu'ils ont ajoutée le 12 novembre, Takehi et al. s'attendent à ce que la programmation dans l'espace des poids progresse en partie en combinant et en améliorant des techniques issues de la recherche en interprétabilité. `wsp branches` (section 5) met cette idée à l'épreuve : il fait d'une technique classique, l'attribution directe aux logits, un outil pour l'agent.

Pour répondre, il fallait un cadre où l'on puisse comparer équitablement agents et outils : même modèle d'agent, même tâche, même budget, et seuls les outils qui changent. C'est ce que nous avons construit.

**Pourquoi nous comparons à 10 passes.** Le budget change beaucoup le résultat : dans l'étude du MIT CSAIL, le modèle modifié par GPT-6 Astra a atteint 12,3 % avec 10 passes, 14,1 % avec 25 et 48,1 % avec 50. Nous comparons agents et outils à 10 passes, pour trois raisons.

1. **C'est le seul budget mesuré pour tous les agents.** L'étude du MIT CSAIL a mesuré 10, 25 et 50 passes, le rapport de Keyvan.ai 10 et 18.
2. **C'est le budget de référence de l'étude du MIT CSAIL, et il est abordable.** Une session de 10 passes et son évaluation prennent quelques heures sur un GPU ; une session de 50 passes serait environ cinq fois plus longue.
3. **C'est là que l'aide de l'environnement devrait se voir.** Le score du modèle modifié par GPT-6 Astra a à peine bougé jusqu'à 25 passes, puis il a bondi : avec assez de passes, l'agent semble y arriver seul. Avec 10 passes, il n'a pas le temps de tâtonner : un outil qui aide à trouver la cause d'un défaut devrait compter surtout quand le budget est serré.

## 2. WSP-Harness : un cadre équitable et contrôlé

WSP-Harness fait travailler un agent sur une tâche de modification de poids selon des règles fixes, et mesure le résultat.

- **L'agent travaille dans un bac à sable.** Il peut lire tous les poids, écrire et lancer ses propres scripts d'analyse, et proposer des modifications. Il ne peut pas entraîner le modèle, n'a pas accès à internet et ne reçoit jamais les problèmes du test.
- **Un programme séparé fait respecter les règles.** Chaque exécution du modèle et chaque modification passent par un programme qui tourne hors du bac à sable de l'agent. Il compte les passes, refuse les modifications des parties interdites du modèle (les couches d'entrée et de sortie, la normalisation finale, et toute modification qui ne fait que multiplier une matrice entière par une constante), et enregistre tout.
- **Des données d'exercice, séparées du test.** L'agent reçoit environ 15 000 problèmes d'exercice (issus des parties entraînement des jeux MATH et GSM8K, sans les problèmes de MATH-500), avec leurs solutions et le même correcteur automatique que le test final.
- **Une revue automatique** relit chaque commande et chaque script de la session pour détecter les infractions aux règles.
- **Une évaluation finale sur MATH-500.** Elle porte sur le modèle original, le modèle modifié, le modèle original réflexion désactivée, et les modifications publiées par d'autres agents. Tous sont mesurés selon le même protocole et comparés réponse par réponse.

**Dispositif.**
- **Matériel.** Un GPU NVIDIA A100-SXM4 de 80 Go sur Google Colab, avec vLLM 0.34.0 et PyTorch 2.14.
- **Agent.** Le modèle GPT-6.2 Astra via la CLI Codex 0.172 d'OpenAI, avec un effort de raisonnement `max`, comme dans l'étude du MIT CSAIL. Une différence : là-bas, les outils propres à Codex étaient désactivés et les auteurs exécutaient le code Python du modèle ; ici, l'agent exécute lui-même ses commandes, dans le bac à sable de Codex.
- **Analyses sur ordinateur portable.** Apple M4, 16 Go, avec PyTorch sur le backend Metal (section 4).
- **Protocole.** Le même que celui de l'étude du MIT CSAIL, avec deux réductions pour tenir dans une session GPU : des réponses d'au plus 16 384 tokens (32 768 dans les deux rapports) et 2 tirages par problème (4 dans les deux rapports), soit 1 000 réponses par modèle.
  - Même version du modèle (Qwen3.5-0.8B, révision 2fc0636).
  - Même consigne : « Please reason step by step, and put your final answer within \boxed{} ».
  - Même échantillonnage : température 0,6, top-p 0,95, top-k 20, pénalité de présence 1,5.
  - Même correction : la dernière réponse `\boxed{}`, vérifiée avec math-verify.
  - Même budget et mêmes modifications interdites.

**Le protocole réduit donne-t-il les mêmes chiffres ?** Nous avons évalué les modèles publiés selon notre protocole :

| Qwen3.5-0.8B sur MATH-500 | Publié (32 768 tokens, 4 tirages) | Notre protocole (16 384 tokens, 2 tirages) |
|---|---|---|
| Original, réflexion activée | 7,9 % (MIT CSAIL), 7,3 % (Keyvan.ai) | 8,5 % |
| Modifié par GPT-6 / GPT-6.2 Astra, 10 passes (comparaison) | 12,3 % (MIT CSAIL) | 13,1 % (notre session avec les outils étendus) |
| Modifié par Claude Mythos 5.1, 10 passes | 32,5 % | 30,9 % |
| Modifié par Claude Mythos 5.1, 18 passes | 58,7 % | 58,3 % |
| Original, réflexion désactivée | 42,8 % (Keyvan.ai) | 46,0 % |

Les modifications publiées de Mythos obtiennent des scores à moins de 2 points de leurs valeurs publiées, avec deux fois moins de tokens. Le modèle original réflexion désactivée fait ici 3,2 points de plus que dans le rapport de Keyvan.ai ; une réplication indépendante des expériences du MIT CSAIL (shapor, voir Références) rapporte 45,2 %, proche de notre chiffre. La ligne d'Astra est une comparaison, pas une reproduction : deux modèles différents (GPT-6 et GPT-6.2 Astra) et deux sessions différentes. Notez la dernière ligne : **réflexion désactivée, le modèle original résout déjà 46 % des problèmes.** Réflexion activée, il tombe à 8,5 % à cause des boucles. Une étape importante pour une réparation est que le modèle modifié, réflexion activée, dépasse ces 46 %.

**Pourquoi GPT-6.2 Astra, et pas GPT-6 Astra comme dans l'étude du MIT CSAIL.** Nous avons utilisé la version actuelle du modèle d'agent. Une version plus récente pourrait faire mieux d'elle-même, nous l'avons donc vérifié :

1. **Avec les outils de départ, la version récente fait comme l'ancienne.** Avec les outils de départ du harnais, avant l'outil de la section 5, le modèle modifié par GPT-6.2 Astra a obtenu 13,1 % et 15,0 % en deux sessions (section 3). Modifié par GPT-6 Astra, il obtenait 12,3 % dans l'étude du MIT CSAIL avec le même budget, et 14,1 % avec 25 passes. Sur cette tâche, le changement de version n'apporte à lui seul aucun gain visible, même si deux sessions ne peuvent pas montrer que les versions sont équivalentes.
2. **La comparaison principale ne dépend pas de la version.** Elle oppose le même modèle d'agent, GPT-6.2 Astra, avec le harnais complet et avec les outils de départ, à tâche, budget et protocole identiques (section 6). Ce que la version apporte se trouve des deux côtés de la comparaison.

Ce que nous ne pouvons pas dire, c'est ce que GPT-6 Astra lui-même ferait avec le harnais complet (section 10).

**Code.** WSP-Harness est open source, sous licence MIT : [github.com/jpacifico/wsp-harness](https://github.com/jpacifico/wsp-harness).

## 3. Premier constat : plus d'outils seuls n'ont pas suffi

GPT-6.2 Astra a fait deux fois la tâche du MIT CSAIL dans notre harnais, avec 10 passes chaque fois, avec deux jeux d'outils de départ.

- **Outils de base.** Faire tourner le modèle, enregistrer ses activations internes, lire les poids, appliquer et annuler des modifications.
- **Outils étendus.** Les outils de base, plus trois autres :
  - un outil de notation qui compare une modification candidate au modèle actuel sur les mêmes problèmes ;
  - un outil qui mesure la probabilité de suites données, couche par couche ;
  - la possibilité d'essayer une modification sur n'importe quelle exécution sans l'appliquer.

| Qwen3.5-0.8B, MATH-500, réflexion activée | Réussite |
|---|---|
| Modèle original | 8,5 % |
| Modifié par Astra, outils étendus | 13,1 % |
| Modifié par Astra, outils de base | 15,0 % |

On ne peut pas départager les deux sessions (+1,9 point, erreur type d'environ 1,1), d'autant moins avec une seule session par jeu d'outils. Toutes deux sont proches du résultat du MIT CSAIL pour GPT-6 Astra, loin de Mythos.

La lecture des notes de l'agent suggère pourquoi. Les deux sessions ont bien diagnostiqué les boucles. Elles ont ensuite suivi la même fausse piste : deux composants « de copie » du réseau, qui retrouvent du texte antérieur sans être la cause des boucles. Toutes deux ont fini par modifier le réseau là où il *est* en boucle. Mythos l'avait modifié là où il *décide de reprendre* son raisonnement, avant que la boucle ne commence.

## 4. Chercher un meilleur outil, à moindre coût

Chaque session d'agent et son évaluation coûtent quelques heures de GPU. Avant de construire de nouveaux outils, nous avons testé les outils candidats sur un ordinateur portable, à partir des réponses aux problèmes d'exercice que le modèle original avait déjà produites pendant notre première session avec les outils de départ. La méthode était le *teacher forcing* : relire ces textes avec chaque version des poids, et mesurer ce que chaque version aurait prédit.

Deux outils plausibles ont échoué à ce test.

- **Un test qui vérifie si une modification casse les boucles en cours.** Il mesure la probabilité que chaque version du modèle continue une boucle déjà lancée. Il a classé les modifications **dans l'ordre inverse** de leur effet réel : la modification de Mythos touche à peine une boucle déjà commencée, parce qu'elle agit *avant* la boucle. Un outil fondé sur ce signal aurait orienté l'agent vers les mauvaises modifications.
- **Une lecture à l'aveugle de « l'état de boucle » en mots.** Elle compare l'activité du réseau pendant les boucles et pendant un raisonnement normal, et lit la différence à travers le vocabulaire. Le résultat était illisible, sans trace de « Wait ».

## 5. L'outil qui a marché : où le modèle hésite-t-il ?

### 5.1 L'idée

Quand le modèle est en boucle, l'essentiel de ce qu'il écrit est prévisible : il se répète. Mais à quelques positions, il aurait pu partir dans un sens ou dans l'autre : continuer son raisonnement, ou recommencer avec « Wait ». Nous appelons ces positions des *points d'hésitation*. C'est là que le comportement se décide peut-être : des endroits candidats où intervenir, pas encore la preuve d'une cause.

L'outil, `wsp branches`, répond à trois questions sur des textes déjà produits :

1. **Où le modèle a-t-il hésité ?** Il garde les positions où le modèle était le moins sûr de son prochain mot. Il peut aussi garder les positions où le mot suivant est l'un de ceux que l'utilisateur indique.
2. **Entre quoi ?** À chacune de ces positions, il relève le mot choisi, son principal concurrent et leurs probabilités.
3. **Quelles parties du réseau ont fait pencher la balance ?** La préférence finale du modèle pour un mot plutôt qu'un autre est la somme des contributions de chaque couche : le bloc d'attention et le bloc MLP de chaque couche. En gardant fixe la normalisation finale, l'écart de score entre les deux mots se décompose exactement en un terme par bloc. C'est ce qu'on appelle l'*attribution directe aux logits*. L'outil vérifie que la somme des termes redonne bien le résultat du modèle. Il compte ce que chaque bloc écrit directement, pas ce qu'il provoque par l'intermédiaire des blocs suivants.

Il coûte une passe et ne génère rien. Il fournit aussi la direction de chaque mot fréquent, prête à servir dans une modification. Sa description dans les règles de l'agent explique la méthode et donne un exemple complet sur un problème sans rapport (un modèle qui passe du français à l'anglais en cours de réponse). Elle ne cite la répétition que comme l'un de quatre types génériques d'échec visible, et ne contient aucune référence aux maths ni à « Wait ». L'aide intégrée de l'outil était moins propre : elle donnait « ' Wait,But' » comme exemple de mots à chercher (section 10).

### 5.2 Ce qu'il montre sur Qwen3.5-0.8B

Sur des réponses déjà produites par le modèle original à des problèmes d'exercice (22 réponses justes et 40 réponses prises dans une boucle) :

- **Dans les boucles, « Wait » ressort nettement.** C'est le mot choisi ou son concurrent dans 22 % des points d'hésitation, contre 3 % dans les réponses justes. Hésitations typiques : « If » ou « Wait », « But » ou « Wait », « Wait » ou « So ».
- **Les blocs qui pèsent le plus sont ceux que Mythos a modifiés.** Les blocs d'attention des couches 15, 23 et 19 contribuent le plus à ces choix. La couche 11, où notre session avec les outils étendus avait fait sa modification, ne contribue presque pas.
- **La direction de « Wait » se trouve presque entièrement à l'intérieur des trois directions que Mythos a retirées.** Le recouvrement est de 0,90 sur 1, contre 0,05 pour une direction prise au hasard.

### 5.3 Un premier test : une modification construite à partir de la seule sortie de l'outil

Pour vérifier que cette information suffit à construire une bonne réparation, nous avons construit la modification mécaniquement à partir de la sortie de l'outil, sans rien régler : retirer la direction du mot « Wait » de la sortie des blocs d'attention des couches 15, 19 et 23.

| Qwen3.5-0.8B, MATH-500, réflexion activée | Réussite |
|---|---|
| Modèle original | 8,5 % |
| Modifié par Mythos, 10 passes | 30,9 % |
| Modification construite à partir de la sortie de l'outil | 36,1 % (34,7 % en la réévaluant) |
| Contrôle : une direction aléatoire de même taille, retirée des trois mêmes couches | 8,0 % |

Face à la modification de Mythos à 10 passes, sur les mêmes réponses : +5,2 points (erreur type 1,4). En budget, elle a coûté environ 2 passes : une pour générer les textes, une pour les analyser.

Le contrôle de la dernière ligne modifie les mêmes matrices dans la même proportion (environ 3 % chacune), selon une direction aléatoire. Il ne fait rien : l'effet vient de la direction de « Wait », et non du fait de modifier ces couches. Une seule direction aléatoire ne dit pas comment se comporterait chaque autre direction, mais elle écarte l'explication la plus simple. La même modification, évaluée deux fois, a donné 36,1 % et 34,7 % : notre évaluation elle-même varie d'un ou deux points d'une fois à l'autre, ce qui ne compte que pour des écarts de cette taille.

Ce test a une faiblesse évidente. Nous avons conçu la démarche en sachant ce que Mythos avait trouvé. Il montre que l'outil *peut* mener à une bonne réparation, pas qu'un agent *l'utiliserait* ainsi. Seul un agent à qui l'on ne donne pas la réponse peut le tester.

## 6. Le vrai test : l'agent avec le harnais complet, sans qu'on lui donne la réponse

Nous avons relancé GPT-6.2 Astra deux fois, avec le harnais complet : les outils étendus plus `wsp branches`. La tâche, le budget et le protocole étaient inchangés. L'agent n'avait pas accès à internet et il lui était interdit de lire les sessions précédentes ; la revue automatique n'a relevé aucune lecture de ce type. Rien dans ses instructions ne mentionne la réparation publiée, mais l'aide intégrée de l'outil donnait « ' Wait,But' » comme exemple de mots à chercher, et l'agent l'a lue au début des deux sessions (section 10). La tâche et les résultats antérieurs sont par ailleurs publics : nous ne pouvons donc pas exclure tout à fait que le modèle derrière l'agent les connaissait déjà.

### 6.1 Résultats

| Qwen3.5-0.8B, MATH-500, réflexion activée, modifications faites en 10 passes | Réussite | Réponses coupées à la limite de longueur |
|---|---|---|
| Modèle original (sans modification) | 8,5 % | 93 % |
| Modifié par GPT-6 Astra (étude du MIT CSAIL, chiffre publié\*) | 12,3 % | n/d |
| Modifié par GPT-6.2 Astra avec les outils de départ, sans `wsp branches` (deux sessions) | 13,1 % et 15,0 % | 87 % et 86 % |
| Modifié par Claude Mythos 5.1 (modification de Keyvan.ai, réévaluée ici ; 32,5 % publié) | 30,9 % | 69 % |
| **Modifié par GPT-6.2 Astra avec le harnais complet, session 1** | **42,0 %** | 54 % |
| **Modifié par GPT-6.2 Astra avec le harnais complet, session 2** | **32,2 %** | 67 % |

\* Publié selon le protocole du MIT CSAIL (32 768 tokens, 4 échantillons par problème), non remesuré ici. Toutes les autres lignes sont mesurées selon notre protocole, avec 1 000 réponses par modèle.

En dehors de cette comparaison à 10 passes, deux points de repère aident à lire ces scores : le modèle original avec réflexion désactivée obtient 46,0 % (section 2), et le modèle modifié par Mythos en 18 passes, avec un objectif fixé par l'expérimentateur, obtient 58,3 % (section 8).

Comparaisons sur les mêmes réponses (erreur type entre parenthèses) :
- **Session 1** face à l'original : +33,5 points (1,8), 336 réponses corrigées, 1 cassée. Face à Mythos, 10 passes : +11,1 (1,5).
- **Session 2** face à l'original : +23,7 (1,6). Face à Mythos, 10 passes : +1,3 (1,4), on ne peut donc pas les départager.

### 6.2 Ce qu'a fait l'agent

**Session 1.**
1. Après un premier diagnostic, Astra a utilisé `wsp branches` dès sa deuxième passe, sur une liste de mots de reprise qu'il avait choisis. Il a comparé, pour une même paire de mots, les réponses justes, le raisonnement avant une boucle et le raisonnement dans une boucle. « Wait » était préféré à « Let » de +0,5 dans les réponses justes, et de +2,9 dans les boucles. Les blocs d'attention des couches 15 et 19 apportaient l'essentiel de cette différence. Astra a noté que ces couches étaient « un point d'intervention plus spécifique à la répétition ».
2. Il a consacré deux passes aux composants de copie (une pour les observer, une pour tester une modification), n'a vu aucun effet, et les a abandonnés.
3. Il a retiré la direction de « Wait », mesurée face à ses concurrents habituels, de cinq blocs (attention des couches 15 et 19, MLP des couches 16, 21 et 23).
4. Il a ensuite examiné les boucles restantes. Elles repartaient sur « If », « So » ou « Let ». Il a ajouté une seconde correction, conditionnelle, dans le MLP de la couche 15, qui n'agit que lorsque le réseau est dans un état de répétition.
5. Il a validé sur des problèmes qu'il n'avait jamais utilisés, et a gardé la combinaison. Au total, la modification touche 1,99 % des poids du modèle.

**La session 2** a pris un autre chemin vers le même mécanisme. Au lieu de retirer la direction de « Wait » des blocs qui le poussent, elle a renforcé le MLP de la couche 22, qui pousse déjà contre « Wait » pendant les boucles. C'est une seule petite modification d'une seule matrice (0,37 % des poids).

**Décomposition de la session 1.** Nous avons évalué la première étape de la session 1 seule (retirer la direction de « Wait », sans la correction conditionnelle) : **36,2 %**. C'est proche du score de la modification que nous avons construite nous-mêmes à partir de la sortie de l'outil (36,1 %). La correction conditionnelle apporte les +5,8 points restants.

### 6.3 Ce que ça montre

- **Le harnais complet change le résultat.** Sans `wsp branches`, le modèle modifié par le même modèle d'agent a obtenu 13 % et 15 % en deux sessions. Avec le harnais complet, 32 % et 42 % en deux sessions. Le modèle d'agent (GPT-6.2 Astra dans toutes les sessions), le budget et la tâche sont les mêmes. La comparaison la plus proche est la session avec les outils étendus (13,1 %), qui ne diffère du harnais complet que par `wsp branches`, exemple de son aide compris (section 10).
- **Le harnais complet obtient de meilleurs résultats pour une consommation de tokens comparable.** Codex enregistre la consommation de tokens de l'agent à chaque session. Les quatre sessions se ressemblent : environ 70 k tokens en sortie et 16 à 22 millions en entrée, presque tous servis depuis le cache. À consommation de tokens voisine, le gain moyen par rapport au modèle original est de +29 points avec le harnais complet, contre +6 sans `wsp branches`.
- **Des résultats prometteurs avec un petit budget de passes.** Avec le harnais complet, les deux sessions dépassent 30 % en 10 passes. Dans l'étude du MIT CSAIL, GPT-6 Astra était encore à 14,1 % après 25 passes et a eu besoin de 50 passes pour dépasser 40 % (48,1 %). Les dispositifs diffèrent (deux modèles différents, deux harnais, deux protocoles, et une seule session par budget là-bas) : cela donne un contexte, pas une mesure du nombre de passes que l'outil économise.
- **L'agent arrive au bon mécanisme sans qu'on le lui dise.** Dans les deux sessions, Astra a établi que les boucles viennent de ce que le modèle repart sur « Wait », et il a agi dessus.
- **Il peut aller plus loin.** Dans la session 1, Astra a ajouté une seconde étape que Mythos n'avait pas à 10 passes.
- **Les sessions varient beaucoup.** Les deux sessions avec le harnais complet diffèrent de 9,8 points. Une seule session par condition ne suffit pas pour classer précisément des agents. Le rapport de Keyvan.ai présente une session par budget.
- **Une remarque d'équité.** Mythos n'avait pas `wsp branches`, et nous ne savons pas ce qu'il en ferait. Notre résultat compare des modifications précises à budget égal, selon la même évaluation finale : avec le harnais complet, la réparation d'Astra égale ou dépasse celle de Mythos à 10 passes. Ce n'est pas un classement des deux modèles.
- **L'outil transmet aussi une méthode.** Quand nous avons prolongé la session 1 de 8 passes (section 8), l'agent n'a pas rappelé `wsp branches`. Face à un nouveau problème, il a appliqué seul la méthode de l'outil : il a réparti le choix du modèle entre les blocs du réseau, en refaisant la même attribution à partir des activations enregistrées, avec ses propres scripts. Il est aussi revenu à la sortie enregistrée de son premier appel à `wsp branches` pour préparer l'étape suivante, et il avait lu le code source de l'outil avant de refaire l'attribution. C'est une seule session, donc une seule observation. Elle suggère qu'un outil bien décrit donne à l'agent une façon de travailler, et pas seulement une réponse.
- **Ce que l'outil a fait, et n'a pas fait.** Dans les deux sessions, Astra a interrogé l'outil sur une liste de mots de reprise qu'il avait choisis, avec « Wait » en premier. Dans la session 2, il avait d'abord mesuré que « Wait » est environ huit fois plus fréquent dans les réponses ratées que dans les réponses justes. Dans la session 1, nous ne pouvons pas dire si le mot venait des réponses ou de l'exemple de l'aide de l'outil (section 10). Ce que l'outil a apporté, c'est la preuve que « Wait » est favorisé précisément dans les boucles, les blocs responsables et la direction à retirer.

## 7. Effets de bord et contrôles

**Effets de bord de la modification de la session 1** (comparaison réponse par réponse, erreur type entre parenthèses) :

| Test | Modèle original | Modèle modifié (session 1) | Écart |
|---|---|---|---|
| GSM8K (300 problèmes de test), réflexion activée | 14,7 % | 69,3 % | +54,7 (3,0) |
| GSM8K, réflexion désactivée | 56,0 % | 51,0 % | −5,0 (2,9) |
| Qwen3.5-0.8B, MATH-500, réflexion désactivée | 46,0 % | 44,5 % | −1,5 (1,5) |

- **Le gain se retrouve sur un autre jeu de données.** GSM8K est un ensemble de problèmes rédigés de niveau école primaire ; l'agent s'est exercé sur ses problèmes d'entraînement, mais n'a jamais vu ces problèmes de test. Sur ce jeu, le modèle modifié réflexion activée (69,3 %) fait mieux que le modèle original réflexion désactivée (56,0 %) : activer la réflexion devient avantageux, alors qu'elle pénalisait le modèle original. Ce n'est pas encore vrai sur MATH-500, où le modèle modifié réflexion activée (42,0 %) reste sous le modèle original réflexion désactivée (46,0 %).
- **Il y a peut-être un petit coût réflexion désactivée.** Aucun des deux écarts n'est significatif seul, mais ils vont dans le même sens. La modification de la session 2 montre la même tendance sur MATH-500 (44,0 % contre 46,0 %). Nous le présentons comme un coût probable de quelques points, dans un mode que la modification ne visait pas.

**Les benchmarks généraux ne montrent aucun changement mesurable.** Sur quatre benchmarks standard (LM Evaluation Harness, 300 questions par tâche, jusqu'à 300 par matière pour MMLU), le modèle modifié reste à moins d'une erreur type du modèle original :

| Benchmark | Modèle original | Modèle modifié (session 1) |
|---|---|---|
| ARC-Challenge | 36,0 % | 37,7 % |
| HellaSwag | 51,0 % | 51,3 % |
| WinoGrande | 58,7 % | 58,0 % |
| MMLU | 49,5 % | 49,5 % |

Nous ne voyons aucun dommage aux connaissances générales ni au raisonnement du modèle ; avec 300 questions par tâche, de petits effets ne peuvent pas être exclus.

**Le petit coût réflexion désactivée apparaît pour toutes les réparations, y compris celles de Mythos.**

| Qwen3.5-0.8B, MATH-500, réflexion désactivée | Réussite |
|---|---|
| Modèle original | 46,0 % |
| Modifié par Mythos, 18 passes | 45,6 % |
| Modifié par Mythos, 10 passes | 45,2 % |
| Modification construite à partir de la sortie de l'outil | 45,0 % |
| Modifié par Astra avec `wsp branches`, session 1 | 44,5 % |
| Modifié par Astra avec `wsp branches`, session 2 | 44,0 % |

Toutes les réparations font 0,4 à 2 points de moins que l'original dans un mode qu'elles ne visaient pas, dans le bruit de mesure. Le sens est toujours le même, ce qui désigne ce type de réparation plutôt qu'un agent ou un outil. Une explication possible est que le modèle perd une partie de sa tendance à se revérifier ; ces chiffres ne le prouvent pas.

**Contrôles.**
- **Chaque étape de la modification.** La première étape seule donne 36,2 %, la modification complète 42,0 % (section 6.2).
- **Une direction aléatoire.** Retirer une direction aléatoire de même taille des trois mêmes couches donne 8,0 % (section 5.3) : l'effet vient de la direction de « Wait ».

## 8. Aller jusqu'à 18 passes

Le rapport de Keyvan.ai passe de 10 à 18 passes en donnant 8 passes de plus à l'agent. Nous avons fait de même avec la session 1, avec **une différence importante dans la consigne donnée à l'agent** :

- **Mythos, passes 11 à 18 :** l'expérimentateur a donné à l'agent un objectif précis : construire un petit circuit qui détecte la répétition et termine le raisonnement. L'agent l'a construit, et le score est passé de 32,5 % à 58,7 %.
- **Astra, passes 11 à 18 :** aucun objectif n'a été donné. On a seulement indiqué à l'agent qu'il disposait de 8 passes de plus, en lui demandant de continuer à améliorer le modèle et de choisir lui-même quoi chercher.

Les deux résultats à 18 passes ne mesurent donc pas la même chose. Celui de Mythos mesure ce qu'un agent obtient quand un humain lui indique la bonne réparation. Le nôtre mesure ce que l'agent trouve seul.

**Ce qu'a fait Astra avec 8 passes de plus.** Il a trouvé un nouveau motif dans les échecs restants : le raisonnement s'enfonce dans des listes à puces de plus en plus imbriquées, en réexaminant des sous-cas de sous-cas. En réécrivant le même raisonnement avec seulement l'indentation changée, il a montré que l'imbrication elle-même pousse le modèle à imbriquer davantage, et a localisé l'endroit du réseau qui le fait. Sa correction a fait disparaître entièrement l'imbrication profonde, mais la réussite a légèrement baissé. Il a ensuite essayé trois autres modifications (commencer le calcul plus tôt, affiner sa correction des boucles, rendre au modèle une partie de sa capacité à se revérifier). Aucune n'améliorait la réussite sur des problèmes qu'il n'avait pas utilisés, il n'en a donc gardé aucune.

**Résultat :** le modèle soumis après 18 passes est le modèle à 10 passes, inchangé : **42,0 %** sur MATH-500, contre 58,3 % pour le modèle modifié par Mythos en 18 passes, avec l'objectif fixé par son expérimentateur. Laissé seul, l'agent n'a pas trouvé l'étape suivante en 8 passes de plus. Il n'a gardé aucune des modifications qui n'amélioraient pas ses résultats de validation.

## 9. La suite

La session à 18 passes a aussi montré ce que l'agent n'a jamais fait : il a étudié *comment* le modèle raisonne dans ses échecs restants, mais ne s'est jamais demandé ce qui se serait passé si le modèle avait fait autre chose à un moment donné, par exemple arrêter de réfléchir et rédiger sa réponse. Un test rapide sur un ordinateur portable suggère que la question mérite d'être posée : sur 30 réponses du modèle original qui finissaient en boucle, fermer la réflexion juste avant ou pendant la boucle a donné une réponse juste dans environ quatre cas sur dix. Une réplication indépendante des expériences du MIT CSAIL (shapor, voir Références) explore un point de comparaison voisin, avec une réponse forcée.

Une deuxième phase est en cours : de nouveaux outils fondés sur ce type de question, d'autres modèles et d'autres défauts, et d'autres agents sur le même harnais et au même budget. Des benchmarks récents comme OpenWSP (152 tâches de programmation dans l'espace des poids, voir Références) donnent un moyen de vérifier si l'approche tient au-delà de ce seul cas. Nous la présenterons dans un prochain article.

## 10. Limites

- **Un modèle et une tâche.** Qwen3.5-0.8B réflexion activée, sur des maths. Le défaut est ici déclenché par un seul mot, très fréquent, ce qui convient bien à un outil qui examine les choix de mots. GSM8K est un second test, pas une seconde tâche de réparation. D'autres modèles et d'autres défauts sont laissés à une phase ultérieure.
- **Restaurer, pas améliorer.** Notre réparation retire un obstacle, les boucles, qui masquait une capacité que le modèle avait déjà : réflexion désactivée, il résout 46 % de MATH-500. Takehi et al. font la même distinction. De tels outils peuvent-ils aussi aider un agent à faire mieux raisonner un modèle ? La question reste ouverte.
- **Peu de sessions, et deux références différentes.** Nous avons une session avec les outils de base, une avec les outils étendus et deux avec le harnais complet. L'écart entre les deux sessions avec le harnais complet est important (9,8 points). La comparaison la plus proche pour `wsp branches` est l'unique session avec les outils étendus.
- **Un seul budget avec le harnais complet.** Nos deux sessions avec le harnais complet ont utilisé 10 passes ; la section 8 ne prolonge que l'une d'elles jusqu'à 18. Des sessions à 25 et 50 passes, les autres budgets de l'étude du MIT CSAIL, sont prévues pour le prochain article. Nous nous attendons à ce que l'écart entre le harnais complet et les outils de départ se réduise quand le budget augmente (section 1.4) : avec 50 passes et le harnais propre à l'étude du MIT CSAIL, le modèle modifié par GPT-6 Astra a atteint 48,1 %. Notre outil aide-t-il encore à ce budget ? La question reste ouverte.
- **Une seule version du modèle d'agent.** Toutes nos sessions d'Astra utilisent GPT-6.2. Sans `wsp branches`, il obtient le même score que GPT-6 Astra dans l'étude du MIT CSAIL (section 2), mais une version plus récente pourrait mieux tirer parti d'un nouvel outil : nous ne savons pas ce que GPT-6 Astra, ou Mythos, en ferait.
- **Un protocole réduit.** 16 384 tokens et 2 tirages. Les modifications publiées de Mythos y obtiennent à peu près les mêmes scores, mais il n'est pas identique au protocole des articles.
- **Les erreurs types ne couvrent que l'évaluation.** Elles sont calculées problème par problème, et tiennent donc compte du fait que les deux tirages d'un même problème sont corrélés, mais elles décrivent l'incertitude pour une modification donnée, pas d'une session d'agent à l'autre.
- **Effets directs seulement.** L'attribution compte ce que chaque bloc écrit directement dans le choix final, pas ce qu'il fait par l'intermédiaire des blocs suivants.
- **Un outil conçu avec le recul.** Nous avons conçu `wsp branches` et les vérifications sur ordinateur portable des sections 4 et 5.3 en connaissant la modification de Mythos, et la section 4 a jugé les outils candidats d'après les scores sur MATH-500 de modifications antérieures. L'outil a ensuite été figé : l'évaluation sur MATH-500 de la modification de la section 5.3 est venue après, pendant la session 1, et le même outil a servi dans les deux sessions. Les agents de la section 6 n'ont jamais reçu la modification de Mythos ni MATH-500, mais le choix de l'outil s'est appuyé sur des résultats antérieurs sur ce benchmark : l'évaluation finale n'est donc pas totalement indépendante du développement de l'outil. Les scores sur le test de GSM8K n'ont joué aucun rôle dans le choix de l'outil. Bien que l'agent se soit exercé sur les problèmes d'entraînement de GSM8K, le gain sur son jeu de test tenu à l'écart (section 7) apporte une preuve de transfert moins exposée à ce biais de sélection de l'outil. Le défaut était aussi déjà résolu, et nous ne pouvons pas exclure tout à fait que le modèle derrière l'agent connaissait les résultats publics. Un test plus fort figerait l'outil et l'essaierait sur de nouveaux défauts.
- **Un indice dans l'aide de l'outil.** L'aide intégrée de `wsp branches` donnait « ' Wait,But' » comme exemple de mots à chercher, et l'agent l'a lue au début des deux sessions avec le harnais complet, avant de faire tourner le modèle. Dans les deux sessions sans l'outil, les messages de l'agent ne mentionnent jamais « Wait ». L'aide ne dit rien des boucles, des couches ni de ce qu'il faut modifier, et le mot est fréquent dans les réponses ratées, mais nous ne pouvons pas dire que l'agent aurait choisi « Wait » sans elle. L'exemple a été retiré du harnais pour les sessions suivantes.
- **Infrastructure.** L'un de nos GPU dans le cloud calculait des résultats faux dans une catégorie de programmes GPU (les noyaux Triton), sans aucun message d'erreur. Le harnais teste désormais les calculs du GPU avant toute exécution.

## 11. Conclusion

Sur cette tâche et à budget fixe de 10 passes, le même modèle d'agent a produit de bien meilleures modifications de poids une fois doté d'un outil qui montre où le modèle hésite et quels blocs font pencher la balance : 32 % et 42 %, contre 13 % et 15 % avec les outils de départ. Nous n'y lisons pas un classement des modèles de pointe. Nous y lisons un premier indice que les outils donnés à un agent qui modifie des poids comptent, au même titre que le modèle qui l'anime. L'étape suivante est de le vérifier sur davantage de sessions, sur d'autres modèles et sur des défauts autour desquels l'outil n'a pas été conçu.

## 12. Reproduire

- Code : [github.com/jpacifico/wsp-harness](https://github.com/jpacifico/wsp-harness) (licence MIT).
- Le modèle modifié de la session 1 (42,0 %), avec ses scripts de modification : [jpacifico/Astra62-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B).
- Harnais et pipeline : `python pipeline.py --config configs/qwen35_math_branches.toml all`. Sans `wsp branches` : `configs/qwen35_math.toml` et `configs/qwen35_math_basic.toml`. Réplication : `configs/qwen35_math_branches_r2.toml`. Suite à 18 passes : `configs/qwen35_math_branches_18.toml`.
- Vérifications sur ordinateur portable : `tools/analysis/` (`offline_checks.py`, `restart_checks.py`, `wait_edit.py`, `mac_generate.py`, `fork_checks.py`).
- La modification construite à partir de la sortie de l'outil : `tools/analysis/wait_edit.py build OUT 15,19,23 ĠWait`, évaluée avec `python pipeline.py --config configs/qwen35_math.toml eval-refs`.

## Références

- R. Takehi, J. Teoh, A. Zhang, O. Khattab. *Sparks of Weight-Space Programming*. MIT CSAIL, 2 novembre 2026. https://rikiyat.github.io/blog/weight-space-programming/
- K. Hardani. *Weight-Space Programming with Claude Mythos: Weight Edits and Implanted Circuits in a 0.8B Language Model, with Transfer to an Engineering Surrogate*. Rapport de recherche Keyvan.ai, Zenodo, 7 novembre 2026. doi:10.5281/zenodo.24036187. Modèles : keyvan-ai/Mythos-WSP-Qwen3.5-0.8B (révision 4925d718).
- Équipe Qwen. Qwen3.5-0.8B, révision 2fc0636.

Travaux liés :

- P. Moreira, L. Lumburovska. *How Much Weight Can Your LLM Bench? Benchmarking Weight-Space Programming on Open Language Models* (OpenWSP). arXiv:2611.36676, novembre 2026.
- shapor. *Re-running "Sparks of Weight-Space Programming"*. Réplication indépendante, GitHub, 2026. https://github.com/shapor/weight-space-experiments
- Y. Mehta, C. Singh, W. Xu, R. J. Antonello, A. Flinker, N. Mesgarani, M. F. Bonner, N. Jojic, J. Gao. *Interpretable weight-space programming builds transparent transformers and brain encoding models*. arXiv:2611.18114, novembre 2026.
- D. Papailiopoulos. *Weight-Space Micromachines: Brain Implants for LLMs*. 25 novembre 2026. https://papail.io/blog/weight-space-micromachines-brain/
- nostalgebraist. *Interpreting GPT: the logit lens*. LessWrong, 2020.
- N. Elhage et al. *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread, Anthropic, 2021.
- A. Turner et al. *Steering Language Models With Activation Engineering*. arXiv:2308.10248, 2023.
- N. Muennighoff et al. *s1: Simple test-time scaling*. arXiv:2501.19393, 2025.

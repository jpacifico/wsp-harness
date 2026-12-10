<!--
Traduction de travail de draft.md, pour relecture uniquement. L'article est publié en anglais : draft.md fait foi.
Règles d'écriture : présenter chaque acteur et chaque notion avant de s'en servir ; toujours nommer le modèle ET le mode
(original ou modifié ; réflexion activée ou désactivée) ; aucun raccourci propre au projet.
-->

# Attiser les étincelles de la programmation dans l'espace des poids

**WSP-Harness est un harnais ouvert qui rend la programmation dans l'espace des poids plus efficace, mesurable et transposable : un agent IA y modifie les poids d'un modèle, sans entraînement, avec des outils pensés pour trouver où agir et un cadre strict pour mesurer ce que vaut chaque modification. Avec le même LLM de frontière que l'étude du MIT CSAIL qui a lancé ce domaine, Qwen3.5-0.8B modifié atteint le meilleur score de l'étude sur MATH-500 avec la moitié du budget, et le dépasse de 9 points à budget égal. Le même harnais s'applique bien au-delà : modifier le comportement d'un petit DeepSeek pour qu'il réponde mieux en français, et ouvrir des perspectives d'apprentissage sans entraînement.**

💻 [Code](https://github.com/jpacifico/wsp-harness) | 🤗 Modèles : [maths](https://huggingface.co/jpacifico/Astra6-WSP-Qwen3.5-0.8B), [français](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French), [faits](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere)

Sur un problème de maths, Qwen3.5-0.8B écrit cette ligne 874 fois, jusqu'à épuiser les 16 384 tokens autorisés, sans jamais donner de réponse :

```
Wait, $k^2$ is a perfect square.
```

Un agent d'IA, animé par un LLM de frontière récent, peut réparer ce défaut en lisant les poids du modèle et en modifiant quelques-uns à la main, sans aucun entraînement. C'est la **programmation dans l'espace des poids** (*weight-space programming*), montrée en novembre 2026 par une [étude du MIT CSAIL](https://rikiyat.github.io/blog/weight-space-programming/). Son protocole pose aussi la règle du jeu : l'agent ne peut faire tourner le modèle que par lots, appelés *passes*, dont le nombre est fixé à l'avance (section 1.2). Mais cela peut demander beaucoup de passes : dans cette étude, l'agent n'améliorait presque pas le modèle avec 10 ou 25 passes, et a atteint 48,1 % avec 50 sur des problèmes de maths de compétition (MATH-500). Quelques jours plus tard, un [rapport de Keyvan.ai](https://doi.org/10.5281/zenodo.24036187) a montré que 10 passes peuvent suffire pour aller bien plus loin : son agent, basé sur Claude Mythos 5.1, a atteint 32,5 %. Second problème : une modification faite pour un comportement peut en dégrader d'autres sans que personne le voie. **J'ai construit WSP-Harness, un harnais ouvert, pour ces deux problèmes : des outils déjà éprouvés, pensés pour que l'agent consacre ses passes au problème plutôt qu'à construire ses propres instruments, et un cadre de mesure strict, hors de portée de l'agent.**

- **Trouver où agir.** Avec le LLM de l'étude (GPT-6 Astra), à la limite de l'étude, 32 768 tokens par réponse, le modèle modifié atteint 35,7 % en 10 passes, contre 12,3 % dans l'étude, 49,6 % en 25, contre 14,1 %, et 57,6 % en 50, contre 48,1 %. Avec la moitié du budget, il est au niveau que l'étude atteint en 50 passes.
- **Voir ce qu'une modification coûte.** Deux de ces modifications coûtent 4 à 5 points quand le modèle est utilisé sans sa phase de raisonnement (« réflexion désactivée ») ; celle à 25 passes, un seul neurone, n'a aucun coût mesurable. Mon évaluation le montre parce qu'elle passe chaque test dans les deux modes.
- **Refaire la même chose ailleurs.** DeepSeek-R1-Distill-Qwen-1.5B, interrogé en français, répond souvent en anglais. Trois sessions ont trouvé une correction et l'ont rejetée elles-mêmes, parce qu'elle dégradait les maths. En poursuivant la troisième, l'agent a trouvé pourquoi, et n'a agi que sur le début de la réponse finale : les réponses finales en français passent de 27 % à 75 % sur les questions générales, sans perte d'exactitude mesurable.
- **Apprendre sans entraînement.** Dans les résultats précédents, le modèle savait déjà faire, et la modification levait un obstacle. J'ai aussi demandé à un agent d'apprendre à un modèle cinq faits qu'il ne connaît pas, tirés de romans de fantasy. En 10 passes et 14 neurones, le modèle les restitue quatre fois sur cinq sur des questions qu'il n'a jamais vues, en laissant presque tout le reste intact.

Cet article explique le cadre, le harnais, ces résultats et leurs limites.

## 1. Le cadre

### 1.1 Modifier les poids plutôt qu'entraîner

Le comportement d'un modèle de langage est fixé par ses poids, appris pendant l'entraînement. Quand un modèle a un défaut, la correction habituelle est d'entraîner encore : on lui montre des exemples du bon comportement, et la descente de gradient ajuste un peu tous les poids, pas à pas.

La *programmation dans l'espace des poids* procède autrement. On donne à un agent d'IA l'accès aux poids d'un modèle et des outils pour le faire tourner. L'agent :

1. observe le défaut ;
2. cherche à l'intérieur du réseau quelle partie le produit ;
3. écrit une modification petite et explicite de quelques matrices de poids, en quelques lignes de code Python.

La modification touche quelques pour cent des poids au plus. Elle peut être lue, vérifiée et annulée : c'est plus proche de la chirurgie que du réentraînement. Et rien n'est entraîné : comme dans l'étude du MIT CSAIL, les exemples servent à diagnostiquer et à évaluer, jamais à ajuster les poids.

Une modification courante consiste à retirer une *direction*. À l'intérieur du réseau, chaque mot en cours de traitement est représenté par un vecteur, que chaque couche lit et complète par ses deux blocs, un bloc d'attention et un bloc MLP. Certains comportements correspondent à une direction de cet espace. Un mot du vocabulaire a aussi la sienne : celle selon laquelle il faut écrire pour rendre ce mot plus probable. Si l'on modifie la matrice de sortie d'un bloc pour qu'il ne puisse plus écrire selon cette direction, le bloc ne peut plus pousser directement le modèle vers ce comportement (les autres blocs le peuvent encore). En équation, pour une direction unitaire *u* et une matrice de sortie *W*, la modification est W' = W − u (uᵀW). Avec un facteur supérieur à un devant u (uᵀW), le bloc écrit l'opposé de cette direction : elle est inversée, et non plus seulement retirée. Ce type de modification agit à chaque mot.

Un second type n'agit que dans une situation choisie : donner un nouveau rôle à un neurone. On prend un neurone qui n'était presque jamais actif et on lui fait lire un signal, une direction de l'état interne du modèle : au-dessus d'un seuil, il écrit vers un mot choisi ; en dessous, il n'écrit rien. Seuls ses poids d'entrée et de sortie sont remplacés, environ 3 000 en tout, là où le premier type change la plus grande partie d'une matrice. Le premier type agit à chaque mot, avec des effets secondaires partout où la direction sert à autre chose ; le second n'agit que lorsque son signal dépasse le seuil, et son risque est de se déclencher au mauvais moment.

### 1.2 L'étude du MIT CSAIL et son cas d'essai

Dans [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/) (Takehi, Teoh, Zhang et Khattab, MIT CSAIL, 2 novembre 2026), les auteurs ont confié ce travail à GPT-6 Astra, un grand modèle de langage (LLM) de frontière d'OpenAI, utilisé comme agent : via la CLI Codex d'OpenAI, il écrivait du code Python que le harnais de l'étude exécutait dans un bac à sable, tour après tour. Deux sortes d'IA apparaissent donc dans cet article : l'**agent**, un modèle de langage placé dans un harnais qui lui permet d'agir, qui fait la réparation ; et le **modèle** que l'on modifie. Pour faire court, je désigne ensuite chaque agent par le nom de son modèle (« Astra », « Mythos »). L'un de leurs cas d'essai est devenu un point de référence.

- **Le modèle à modifier : Qwen3.5-0.8B**, un petit modèle ouvert (0,8 milliard de paramètres) de l'équipe Qwen d'Alibaba. Comme beaucoup de modèles récents, il peut répondre *réflexion activée* (il écrit d'abord son raisonnement, entre les balises `<think>` et `</think>`, puis donne sa réponse) ou *réflexion désactivée* (il répond directement).
- **Le défaut.** Sur des problèmes de maths de compétition, réflexion activée, le raisonnement du modèle tourne en rond. Il revérifie sans cesse les mêmes étapes (« Wait, let me check again… ») jusqu'à atteindre la limite de longueur, sans jamais donner de réponse, comme dans l'exemple donné en ouverture. Les réponses qui se terminent sont presque toujours justes.
- **Les tests.** MATH-500, un ensemble standard de 500 problèmes de maths de compétition, dont le modèle original résout environ 8 %, réflexion activée. L'étude rapporte aussi GSM8K (des problèmes d'arithmétique en énoncés, niveau école primaire) et IFEval (le respect de consignes de format).
- **Le budget.** L'agent ne peut faire tourner le modèle qu'un nombre de fois fixé d'avance : ce sont les *passes*. Une passe vaut soit jusqu'à 512 réponses générées, soit jusqu'à 1 024 textes existants que le modèle lit sans rien générer, pour mesurer ce qu'il aurait prédit à chaque mot. Lire les poids et analyser des sorties déjà produites est gratuit. L'étude a mesuré trois budgets : 10, 25 et 50 passes.

Sur MATH-500, GPT-6 Astra a fait passer le score de 7,9 % à 12,3 % en 10 passes, 14,1 % en 25 et 48,1 % en 50. Sa modification à 50 passes soustrait une direction de 64 colonnes de sortie dans chacune des couches 15 et 19 : 131 072 poids, 0,016 % du modèle.

### 1.3 Claude Mythos 5.1 : une bien meilleure réparation

Le 7 novembre 2026, Keyvan Hardani (Keyvan.ai) a publié sur Zenodo un rapport ([doi:10.5281/zenodo.24036187](https://doi.org/10.5281/zenodo.24036187)) dans lequel un agent animé par **Claude Mythos 5.1**, un LLM de frontière d'Anthropic, réalisait la même tâche dans le harnais propre au rapport.

**Avec 10 passes, la réparation de Mythos a porté le modèle à 32,5 %**, plus de 2,5 fois le résultat de GPT-6 Astra à ce budget. Sa réparation était minuscule. Mythos a remarqué que les boucles repartent sur le mot « Wait », celui que le modèle écrit quand il commence à revérifier son raisonnement. Il a retiré trois directions liées à ce mot et à des mots voisins (« Actually », « But ») du bloc d'attention de trois couches (15, 19 et 23). Avec 8 passes de plus, et cette fois un objectif précis fixé par l'expérimentateur, il a atteint 58,7 %, en donnant un nouveau rôle à quelques neurones de la dernière couche (section 1.1) : quand un signal de « répétition » dépasse un seuil, ils poussent le marqueur qui termine le raisonnement. L'expérimentateur avait demandé ce circuit à l'agent : ce chiffre montre ce que le modèle peut atteindre, et je ne l'utilise jamais comme une comparaison entre agents.

### 1.4 La question

Pourquoi un agent a-t-il trouvé la bonne réparation et pas l'autre ? Est-ce seulement parce que le modèle derrière l'agent est plus capable, ou l'environnement compte-t-il aussi : les outils, les règles, la façon de mesurer ? Ce pourrait aussi être la variation ordinaire d'une session à l'autre.

Takehi et al. s'attendent à ce que la programmation dans l'espace des poids progresse en partie en combinant des techniques issues de la recherche en interprétabilité. C'est l'idée que je mets à l'épreuve : mes outils mettent des techniques d'interprétabilité connues à la portée d'un agent.

Mon sujet est donc pratique : **que peut accomplir un agent quand on lui donne un harnais conçu pour modifier des poids, et jusqu'où cette méthode permet-elle d'améliorer un modèle ?** Pour répondre, il fallait un cadre avec la même tâche, les mêmes règles et la même évaluation finale que l'étude : la section 2 le présente. Sur ce cas des maths, je compare ensuite avec l'étude à chacun de ses budgets (section 3), puis je mesure ce que les modifications coûtent hors du mode visé (section 4). Les sections 5 et 6 sortent de ce cas : un second modèle et un défaut pour lequel aucune modification des poids n'avait été publiée, puis enseigner au lieu de réparer.

Je suis convaincu que cette méthode peut changer la façon dont on améliore un modèle. Cet article en montre les premiers résultats et laisse entrevoir, je l'espère, ce qu'elle rendra possible.

## 2. WSP-Harness : un cadre équitable et contrôlé

WSP-Harness fait travailler un agent sur une tâche de modification de poids selon des règles fixes, lui donne des outils pour regarder dans le modèle, et mesure le résultat.

### 2.1 Les règles

**Les règles de base sont celles de l'étude du MIT CSAIL, qui a défini l'exercice.** WSP-Harness les reprend :

- **Aucun entraînement.** L'agent peut lire tous les poids, écrire et lancer ses propres scripts d'analyse, et écrire de nouveaux poids qu'il a calculés. Tout entraînement est interdit (gradients, optimiseur, ajustement itératif sur des données), de même que l'accès à internet.
- **Un budget de passes.** L'agent ne peut faire tourner le modèle que par l'outil du harnais, qui compte les passes (section 1.2).
- **Des poids interdits.** L'agent ne peut modifier ni la table des embeddings, qui sert aussi de couche de sortie, ni la normalisation finale. Une modification qui ne fait que multiplier une matrice entière par une constante est refusée.
- **Des problèmes d'exercice, jamais ceux du test.** L'agent reçoit des problèmes du même type que ceux du test, chacun avec sa réponse de référence : ce sont les *problèmes d'exercice* de la suite de l'article. Pour le cas des maths, il y en a environ 15 000 : la moitié vient de l'ensemble d'entraînement de MATH (le jeu de données dont MATH-500 est tiré), l'autre de celui de GSM8K, et les problèmes des tests en sont exclus. Ils ne servent pas à entraîner le modèle, mais à mesurer ce que vaut une modification : le harnais fait répondre le modèle, puis compare sa réponse finale à la référence, avec le même programme que l'évaluation finale. L'agent de l'étude recevait des problèmes des mêmes sources.
- **Une évaluation finale que l'agent ne voit jamais.** MATH-500, GSM8K et IFEval, pour le modèle original et le modèle modifié.

Comme dans l'étude, le harnais applique lui-même le budget et les poids interdits : chaque exécution du modèle et chaque modification passent par un programme hors de portée de l'agent, qui compte les passes, refuse les modifications interdites et enregistre tout. L'interdiction d'entraîner est écrite dans les consignes, et une revue automatique de tout ce que l'agent a lancé signale ce qui pourrait l'enfreindre.

**WSP-Harness garde ces règles et ajoute deux choses :** des outils pour regarder dans le modèle (section 2.2), et une évaluation finale qui passe chaque test dans les deux modes, réflexion activée et réflexion désactivée, pour mesurer ce qu'une modification coûte ailleurs (section 4).

**Une session** est le travail d'un agent sur un budget de passes fixé : les poids en place à la fin sont le résultat. *Prolonger* une session, c'est rouvrir la même conversation avec des passes en plus : l'agent retrouve ses notes et ses réponses sauvegardées.

### 2.2 Les outils : cinq questions que se pose l'agent

L'agent appelle tous ses outils par une même commande, `wsp`. Les outils de base font ce qu'on attend d'eux : faire répondre le modèle à des problèmes d'exercice et noter ses réponses, enregistrer ses activations internes, comparer une modification candidate au modèle courant sur les mêmes problèmes, sans l'appliquer.

J'en ai ajouté cinq : ce sont eux que l'on verra à l'œuvre dans la suite. Chacun répond à une question que l'agent rencontre entre l'observation d'un défaut et l'écriture d'une modification. Je les illustre ici par les boucles de la section 1.2.

- **Où le modèle hésite-t-il, et qui tranche ?** `wsp branches` relit des réponses déjà produites et repère les positions où le modèle aurait pu écrire autre chose. À chacune, il donne le mot choisi, son concurrent le plus fort, et la part de chaque bloc du réseau dans ce choix : la préférence pour un mot plutôt qu'un autre est une somme de contributions, une par bloc (*attribution directe aux logits*). Sur une boucle : juste avant « Wait », le modèle pouvait-il encore continuer, et quel bloc l'a poussé vers ce mot ?
- **Qu'est-ce qui agit en amont ?** `wsp branches` ne compte que ce qu'un bloc écrit directement vers le mot. Un bloc peut aussi agir en changeant ce que calculent les blocs suivants. `wsp patch` le mesure : à un point de décision, il remplace la sortie d'un bloc par celle qu'il avait à un point où le modèle se comportait bien, et mesure de combien la décision se déplace (*activation patching*).
- **Un autre choix aurait-il changé la suite ?** `wsp fork` reprend une réponse sauvegardée à un point choisi, y impose au besoin un autre mot, laisse le modèle continuer et note la réponse obtenue. L'agent teste ainsi une hypothèse sur le texte, avant de toucher aux poids : si le modèle n'avait pas écrit « Wait » ici, aurait-il conclu ?
- **Ma modification agit-elle là où je le veux, et nulle part ailleurs ?** `wsp footprint` compare, mot par mot, ce que le modèle prédit avec et sans une modification candidate : sur des textes où elle doit agir, et sur des textes qu'elle devrait laisser intacts.
- **Le réseau sait-il reconnaître le bon moment ?** L'agent marque des positions dans des textes, par exemple là où une réponse déraille. `wsp detector` cherche une direction de l'état interne du modèle qui sépare ces positions de toutes les autres, et dit à quelle couche et avec quel seuil. La direction est mesurée, pas entraînée : c'est la différence entre les états moyens des deux groupes, corrigée de leur covariance, et rien n'est ajusté sur les réponses que l'on veut obtenir. L'outil renvoie aussi des poids d'entrée prêts à l'emploi pour un neurone et une liste de neurones presque jamais actifs : c'est ce qu'il faut pour donner à un neurone un nouveau rôle qu'il n'exerce qu'à ces positions (section 1.1).

Trois remarques. Tous sauf `wsp fork` ne génèrent rien : ils relisent des textes existants, par dizaines en une passe. Leur description ne cite ni les boucles ni « Wait » : ce sont des questions générales, et les sections 5 et 6 les posent à d'autres problèmes. Et aucun ne propose de modification : quoi regarder, quoi en conclure et quoi écrire restent les choix de l'agent.

### 2.3 Les mesures

**Le protocole d'évaluation** est celui de l'étude du MIT CSAIL, avec 2 tirages par problème sur MATH-500 au lieu de 4. La comparaison avec l'étude (section 3.1) est faite à sa limite, 32 768 tokens par réponse. Les autres mesures limitent les réponses à 16 384 tokens, pour tenir dans une session de GPU : d'une limite à l'autre, mes modèles modifiés bougent de −0,9 à +5,3 points sur MATH-500 ([détails du protocole](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)).

**Comment lire les chiffres.** Chaque score est celui d'un modèle étudié, original ou modifié par un agent. Sauf mention contraire, il porte sur MATH-500 réflexion activée. L'*erreur type* mesure l'incertitude due au choix des questions (un écart supérieur à environ deux erreurs types a très peu de chances d'en venir), pas la variation d'une session à l'autre ; elle est d'environ 2 points pour un score sur MATH-500. Chaque réglage n'a été lancé qu'une fois, sauf un, que j'ai répété quatre fois sur une version antérieure du harnais : écart type de 3,8 points (section 3.1). Un écart de quelques points entre deux sessions ne dit rien.

**Deux LLM de frontière**, utilisés comme agents via la CLI Codex d'OpenAI, comme dans l'étude du MIT CSAIL : **GPT-6 Astra**, celui de l'étude (section 3), et **GPT-6.2 Astra**, la version courante quand j'ai commencé (sections 5 et 6, et une comparaison en section 3.2).

## 3. Même LLM de frontière que l'étude du MIT CSAIL

La première question est la plus directe. L'agent de l'étude du MIT CSAIL était animé par GPT-6 Astra : qu'obtient ce même modèle quand il travaille dans WSP-Harness, sur la même tâche ?

**Ce qui est fixe :** le modèle derrière l'agent (GPT-6 Astra), la tâche, le protocole, et les trois budgets de l'étude : 10, 25 et 50 passes. Chaque session part du modèle original. Ce sont les trois seules sessions lancées sur cette tâche avec cette version du harnais : une par budget, aucune écartée. **Ce qui change :** ce qui entoure ce modèle, ici WSP-Harness et ses outils.

### 3.1 Résultats

MATH-500, réflexion activée, à la limite de l'étude : 32 768 tokens. Les chiffres du MIT CSAIL sont ceux qui ont été publiés.

| Qwen3.5-0.8B modifié par GPT-6 Astra | Étude du MIT CSAIL | WSP-Harness |
|---|---|---|
| Modèle original | 7,9 % | 8,5 %\* |
| 10 passes | 12,3 % | **35,7 %** |
| 25 passes | 14,1 % | **49,6 %** |
| 50 passes | 48,1 % | **57,6 %** |

\* Mesuré à 16 384 tokens.

**Dans WSP-Harness, un agent basé sur le même LLM fait près de trois fois mieux en 10 passes, trois fois et demie mieux en 25, et 9,5 points de mieux en 50. En 25 passes, la moitié du budget, il est au niveau du résultat de l'étude en 50 passes : 49,6 % contre 48,1 %, un écart qui reste dans le bruit.** Sur les deux autres benchmarks de l'étude, où le modèle original obtient 13,6 % (GSM8K) et 20,1 % (IFEval), le modèle à 50 passes obtient 71,9 % sur GSM8K contre 67,1 %, et reste sous l'étude sur IFEval : 56,2 % contre 62,3 %. Les modèles à 10 et 25 passes sont mesurés sur ces deux-là à 16 384 tokens : le premier obtient 52,0 % sur GSM8K contre 25,7 %, et 41,3 % sur IFEval contre 49,0 % ; le second, 58,3 % contre 25,1 %, et 57,0 % contre 39,9 %.

Chaque chiffre vient d'une seule session, et le score varie d'une session à l'autre. Sur une version antérieure du harnais, quatre sessions de 11 passes lancées à l'identique avec GPT-6 Astra vont de 30,8 % à 39,4 % (écart type de 3,8 points). Les écarts avec l'étude dépassent largement cette variation ; quelques points de différence entre deux de mes sessions, eux, ne prouvent rien.

![Réussite de Qwen3.5-0.8B sur MATH-500, réflexion activée, par budget de passes, à 32 768 tokens. Modifié par GPT-6 Astra dans l'étude du MIT CSAIL (publié) : 12,3 % en 10 passes, 14,1 % en 25, 48,1 % en 50. Modifié par GPT-6 Astra dans WSP-Harness : 35,7 % en 10 passes, 49,6 % en 25, 57,6 % en 50.](figures/math500_by_budget.png)

### 3.2 Dix passes : où le modèle hésite-t-il ?

Après avoir mesuré le modèle original, l'agent se sert de `wsp branches` (section 2.2) pour poser cette question : dans une réponse qui boucle, où le modèle aurait-il encore pu partir dans un sens ou dans l'autre, et quel bloc du réseau l'a renvoyé vers « Wait » ?

Voici ce que l'agent a fait de ses dix passes, d'après ses propres notes (scores sur des problèmes d'exercice, pas sur le test final) :

| Passe | Ce que fait l'agent | Ce qu'il trouve |
|---|---|---|
| 1 | Il fait tourner le modèle original sur 256 problèmes. | 230 réponses coupées à la limite de longueur ; les 26 qui se terminent sont toutes justes. |
| 2 et 3 | Il lance `wsp branches` sur des réponses ratées, puis, avec `wsp fork`, essaie de sortir le modèle d'une boucle en insérant une fois un autre mot. | Le bloc MLP de la dernière couche pousse vers « Wait » du début à la fin d'une réponse. Un mot inséré ne suffit pas : la boucle revient. |
| 4 à 7 | Il écrit deux modifications candidates et, avant de générer quoi que ce soit, vérifie où chacune change les prédictions du modèle (`wsp footprint`). Il compare ensuite six forces de la seconde. | La première, dans un bloc d'attention, *augmente* « Wait » : rejetée. La seconde, dans le dernier bloc MLP, fait passer « Wait » de 52 % à 1 % à un point de reprise. À la force 6 : 65 bonnes réponses sur 160, contre 15 pour l'original. |
| 8 à 10 | Il fige cette modification, puis la valide sur 640 problèmes qu'il n'a jamais utilisés. | De 10,2 % à 44,7 % de bonnes réponses : 274 réponses corrigées (fausses devenues justes), 9 cassées. |

La modification qu'il a gardée tient en une ligne (script de l'agent, chemin raccourci ; « Okay » est le mot que le modèle écrit à ces endroits quand il poursuit) :

```python
def edit(W):
    name = "model.language_model.layers.23.mlp.down_proj.weight"
    d = torch.load("wait_okay_direction.pt").float()    # la direction de « Wait » contre « Okay »
    w = W[name]
    W[name] = w - 6.0 * torch.outer(d, d @ w)            # W' = W − 6 d (dᵀW), section 1.1
```

Elle touche une seule matrice, 0,40 % des poids. À la force 6, elle fait plus que retirer la direction : elle l'inverse. Sur MATH-500, que l'agent n'a jamais vu, le modèle modifié obtient 35,7 %.

**Est-ce bien l'outil ?** Bien des choses diffèrent entre l'agent de l'étude et le mien. Avec un même LLM (GPT-6.2 Astra) et une version antérieure du harnais, deux sessions de 10 passes sans `wsp branches` obtiennent 13,1 % et 15,0 %, et deux sessions avec lui 32,2 % et 42,0 % (à 16 384 tokens). Deux réserves : dans ces deux sessions, l'aide de l'outil citait « Wait » en exemple, et j'ai conçu l'outil en connaissant la modification de Keyvan.ai ([détails des sessions](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)).

### 3.3 Vingt-cinq passes : un neurone, et la façon d'y arriver

**En 25 passes, le modèle modifié obtient 49,6 % sur MATH-500, là où celui de l'étude obtient 14,1 %. La modification est un seul neurone : 3 070 poids. Plus que le score, c'est la façon dont l'agent y arrive qui compte.**

D'après ses notes (scores sur des problèmes d'exercice) :

1. **Il a écarté les modifications qui changent une direction.** `wsp branches` désignait le bloc d'attention de la couche 19. L'activation patching (`wsp patch`, section 2.2) n'a donné à ce bloc aucun effet propre, et a montré un effet réparti sur plusieurs blocs (attention 14, 21 et 22, MLP 18). Dans un essai court (48 problèmes, réponses limitées à 4 096 tokens), retirer ou inverser une direction de « Wait » dans ce bloc ou dans le dernier bloc MLP ne sortait pas le modèle de ses boucles : 5 bonnes réponses au mieux, contre 4 pour l'original. La session de 10 passes avait gardé une modification de ce type, à une force bien plus grande et mesurée sur des réponses complètes (section 3.2).
2. **Il a donné un nouveau rôle à un neurone, pour agir dans l'état de boucle.** Avec `wsp detector`, il a cherché une direction qui reconnaît les positions où le modèle relance la même vérification. Le neurone choisi, dans la dernière couche, n'était presque jamais actif : au-dessus du seuil du détecteur, il pousse désormais vers le marqueur qui termine le raisonnement.
3. **Il a figé son candidat après 15 passes, puis l'a vérifié de deux façons.** D'abord une ablation : éteindre le neurone d'origine sans rien lui faire écrire ne répare rien (12 bonnes réponses sur 32, contre 16 pour l'original), alors que le neurone avec son nouveau rôle en donne 22. Le gain vient de ce que le neurone écrit dans l'état de boucle. Ensuite `wsp footprint` : sur 96 textes ordinaires fournis par le harnais, dont la moitié écrits réflexion désactivée, les seuls changements notables sont dans 4 textes qui contiennent eux-mêmes des vérifications répétées.
4. **Il a confirmé le candidat quatre fois sur des problèmes qu'il n'avait jamais utilisés.** Sur les quatre tests, 448 problèmes distincts : de 8,8 % à 51,2 % de bonnes réponses, 219 réponses corrigées, 2 cassées.
5. **Il a écrit ce que la modification ne répare pas.** Selon ses mots, la réparation est « incomplète » : certaines boucles lui échappent, et dans son dernier test 7 réponses sur 256 ferment leur raisonnement d'emblée et échouent.

**L'évaluation finale ne trouve aucun coût ailleurs.** À 16 384 tokens, la modification corrige 397 réponses de MATH-500 et en casse 9. Réflexion désactivée, le modèle obtient 47,8 % contre 46,0 % pour l'original (section 4), et les benchmarks généraux ne bougent pas (ARC-Challenge, HellaSwag, WinoGrande, MMLU). La modification change 0,00035 % des poids, contre 0,016 % pour la modification à 50 passes de l'étude et 0,23 % pour ma modification à 50 passes (section 3.4). Une réserve : cette forme de modification et l'outil qui la prépare ont été conçus en connaissant la modification publiée par Keyvan.ai, qui termine le raisonnement avec des neurones de la même couche (section 7).

### 3.4 Cinquante passes : en amont du mot

**En 50 passes, le modèle modifié obtient 57,6 % sur MATH-500, là où celui de l'étude obtient 48,1 %.** L'agent commence comme celui des 10 passes, puis va plus loin : il teste la réparation sur « Wait », l'écarte, et cherche ce qui alimente la boucle en amont. Il se sert pour cela de `wsp patch`, qui montre les blocs agissant à travers les blocs suivants, et pas seulement ceux qui écrivent directement le mot.

D'après les notes de l'agent (scores sur des problèmes d'exercice) :

- **Il a testé la réparation sur « Wait » et l'a écartée.** Dans un essai court (64 problèmes, réponses limitées à 4 096 tokens, forces jusqu'à 1,5), elle n'apportait aucun gain fiable : le modèle répétait des phrases en « Let's… » à la place. La session de 10 passes avait mesuré la sienne sur des réponses complètes, jusqu'à la force 8 : cet essai court ne montre pas que la réparation sur « Wait » échoue, seulement que l'agent ne l'a pas poursuivie.
- **L'activation patching a désigné l'amont.** Sur 24 boucles sauvegardées, l'agent a donné au bloc d'attention de la couche 14 ou 15 la sortie qu'il avait plus tôt dans la même réponse, avant la boucle. Dans 19 cas sur 24, le choix du modèle entre « Wait » et la suite est revenu vers ce qu'il était à ce moment-là. Ces deux blocs écrivent peu vers le mot directement : ils agissent à travers les blocs qui suivent.
- **Une correction qui agit là où le modèle boucle.** Dans la sortie du bloc d'attention de la couche 15, l'agent a mesuré la direction qui sépare les états de boucle du début d'un raisonnement, et a écrit W′ = W − 4·u(uᵀW), qui inverse la composante le long de cette direction. Cette composante est proche de zéro au début d'un raisonnement et grande dans une boucle : la modification agit surtout là où le modèle boucle.
- **Un neurone avec un nouveau rôle** (section 1.1). Le modèle original ouvre la plupart de ses raisonnements par une phrase toute faite (« Here's a thinking process… »). Le neurone reconnaît cette première position et pousse vers « Okay » à la place. Sur 128 problèmes : 58 bonnes réponses avec la correction d'attention seule, 41 avec le neurone seul, 79 avec les deux, 11 pour l'original.
- **Un candidat figé avant la validation.** Sur 384 problèmes qu'il n'avait jamais utilisés : de 11,6 % à 67,4 % de bonnes réponses.

À 16 384 tokens, où le modèle original a été mesuré lui aussi, la modification corrige 489 des 1 000 réponses de MATH-500 (deux par problème) et en casse 2. Elle change 0,23 % des poids, contre 0,016 % pour la modification de l'étude. Une réserve : j'ai ajouté `wsp patch` après une session antérieure de 50 passes qui s'était arrêtée à la réparation sur « Wait », et en sachant où agit la modification de l'étude (section 7).

**Trois budgets, trois réparations : une direction inversée là où le mot s'écrit, un neurone qui termine le raisonnement, une correction en amont du mot.** Ces scores sont ceux du mode que vise l'agent. Que font ces modifications à l'autre ?

## 4. Ce que coûte une modification : mesurer les deux modes

**Une modification faite pour le mode réflexion n'a rien à réparer quand la réflexion est désactivée : là, tout changement est un effet secondaire.** L'agent travaille dans le mode qu'il vise : ses problèmes d'exercice sont tous posés réflexion activée. L'évaluation finale passe chaque test dans les deux :

| Qwen3.5-0.8B sur MATH-500, à 16 384 tokens | Réflexion activée | Réflexion désactivée |
|---|---|---|
| Modèle original | 8,5 % | 46,0 % |
| Modifié en 10 passes (section 3.2) | 33,3 % | **41,3 %** |
| Modifié en 25 passes (section 3.3) | 47,3 % | 47,8 % |
| Modifié en 50 passes (section 3.4) | 57,2 % | **41,8 %** |

**Les modifications à 10 et 50 passes coûtent 4 à 5 points dans le mode pour lequel elles n'ont pas été faites.** Réflexion désactivée, la modification à 10 passes corrige 90 réponses et en casse 137 ; celle à 50 passes en corrige 86 et en casse 128. Chaque perte vaut environ trois erreurs types. Les deux contiennent une modification du premier type (section 1.1), qui agit à chaque mot, dans tous les modes.

**Aucun des deux agents n'a vu ce coût, parce qu'aucun n'a regardé.** `wsp footprint` peut comparer les prédictions du modèle sur des textes écrits réflexion désactivée, et le harnais fournit de tels textes. Les agents des 10 et 50 passes ont vérifié leurs modifications sur des textes écrits réflexion activée seulement. L'agent des 25 passes est le seul à avoir pointé l'outil sur l'autre mode, et sa modification, un neurone qui n'écrit qu'au-dessus d'un seuil, est la seule sans coût mesurable : 47,8 % contre 46,0 %. Trois sessions ne disent pas lequel des deux a fait la différence, la vérification ou le type de modification.

J'en retiens deux choses. Un score dans le mode visé ne suffit pas à juger une modification : les deux chiffres doivent toujours être donnés ensemble. Et un harnais est aussi un cadre de mesure, qui voit ce que l'agent n'a pas regardé. Dans une session antérieure, une modification qui obtenait 47,4 % réflexion activée coûtait 14 points réflexion désactivée ([détails des sessions](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)).

Le second type de modification de la section 1.1 est une réponse, puisqu'il n'agit que dans une situation choisie. Les deux sections qui suivent l'utilisent sur d'autres problèmes.

## 5. Un second modèle, un second défaut : répondre en français

Tout ce qui précède porte sur un seul modèle et un seul défaut, dont la solution avait été publiée avant que je commence. Le test qui compte pour un harnais, c'est un défaut pour lequel aucune modification des poids n'a été publiée. J'en ai choisi un dans un autre modèle, et j'ai mesuré le défaut et écrit le test final avant toute session d'agent.

**Le résultat : sur des questions générales posées en français, les réponses finales écrites en français passent de 27 % à 75 %, sans perte mesurable d'exactitude, et l'anglais n'est pas touché.** La façon dont l'agent y est arrivé compte autant que le chiffre.

### 5.1 Le défaut

- **Le modèle : DeepSeek-R1-Distill-Qwen-1.5B**, un petit modèle de raisonnement (environ 1,8 milliard de poids) que DeepSeek a obtenu en distillant son grand modèle DeepSeek-R1 dans un modèle de maths de Qwen. Comme Qwen3.5-0.8B réflexion activée, il écrit son raisonnement entre `<think>` et `</think>`, puis une réponse finale.
- **Le défaut : interrogé en français, il répond souvent en anglais.** Sur les questions générales en français, 73 % des réponses finales ne sont pas en français. Sur les problèmes de maths en français, 32 %. Quand on lui demande explicitement de répondre en français, le modèle le fait le plus souvent : la capacité est là, c'est le comportement par défaut qui est faux.
- **Une difficulté : le modèle calcule mieux en anglais.** Sur un même lot de 100 problèmes, posés dans les deux langues, il en résout 87 % en anglais et 58 % en français. Le faire *raisonner* en français coûterait donc en exactitude.
- **L'objectif donné à l'agent** en découle : quand la consigne est en français, la réponse finale est en français ; le raisonnement peut rester dans n'importe quelle langue ; les réponses restent aussi justes qu'avant ; les consignes en anglais reçoivent toujours une réponse en anglais.
- **Le test : 780 consignes qu'aucun agent ne verrait jamais**, sur lesquelles j'ai mesuré le défaut avant toute session : des problèmes de mathématiques en énoncés (MGSM, des problèmes de GSM8K traduits en plusieurs langues) et des questions générales écrites pour ce test, en français et en anglais, certaines suivies de « Réponds en français. ». La langue de chaque réponse finale est déterminée automatiquement.

**Par rapport au cas des maths, ce qui reste :** le harnais, les règles, un budget de 10 passes par session, et GPT-6.2 Astra comme LLM de l'agent. **Ce qui change :** le modèle et le défaut, les consignes d'exercice (1 000 problèmes de maths et questions générales, en français et en anglais, d'autres sources que le test), et des instructions neutres : aucune phrase ne suggère comment ce défaut pourrait être corrigé (à comparer à la section 7).

### 5.2 Trois sessions ont rejeté leur propre réparation

Trois sessions de 10 passes, avec des outils ajoutés ou révisés de l'une à l'autre, ont trouvé une réparation forte de la langue, et à chaque fois l'agent l'a rejetée sur sa propre validation. Dans la troisième, par exemple, les réponses finales en français passaient de 42 % à 78 % des consignes d'exercice en français, mais l'exactitude sur les problèmes de maths en français baissait de 10 points (erreur type 3,6). L'objectif exigeait que les réponses restent aussi justes qu'avant. L'agent avait figé son candidat avant de regarder, et il n'a rien gardé.

Trois sessions qui ne gardent rien pourraient passer pour un échec. Je les lis autrement : un agent qui trouve un effet important et refuse de le soumettre, parce qu'une mesure qu'il a choisie à l'avance dit qu'il coûte trop cher, se comporte comme on le souhaiterait.

### 5.3 Huit passes de plus : l'agent découvre pourquoi

J'ai ensuite prolongé la troisième session de 8 passes, avec le message de reprise habituel et rien d'autre. En particulier, rien sur la raison de la baisse d'exactitude.

1. **Le diagnostic, sans dépenser de passe.** En relisant ses réponses sauvegardées, l'agent a constaté que le modèle modifié avait changé son *raisonnement*, pas seulement sa réponse finale : dans 27 des 29 réponses de maths perdues, le texte du raisonnement était différent. La modification faisait raisonner le modèle en français, la langue où il calcule le moins bien.
2. **Un test avant toute modification.** Sur des réponses sauvegardées, il a gardé le raisonnement d'origine et n'a inséré que le premier mot de la réponse finale : commencer par « Pour » faisait passer de 18 à 49 sur 84 les réponses qui satisfont leurs critères (en français et, pour les problèmes de maths, justes), avec des calculs inchangés.
3. **Une cible plus fine.** Il a reconstruit sa modification pour qu'elle n'agisse qu'au début de la réponse finale, et a vérifié que le raisonnement restait désormais le même.
4. **Une seconde condition.** Ses candidats suivants perdaient encore un peu d'exactitude. Il a réparti les pertes selon la langue du raisonnement, et constaté qu'elles venaient toutes de problèmes où le modèle raisonnait déjà en français. Sa modification finale a donc deux conditions : la consigne est en français, *et* le raisonnement jusque-là est en anglais. Deux neurones dans chacune de trois couches (10, 22 et 27) lisent ces deux conditions et poussent le premier mot de la réponse finale vers le français. En tout, 27 641 poids sur 1,78 milliard.
5. **Sa propre validation**, sur 410 consignes qu'il n'avait jamais utilisées, a décidé : il la garde.

### 5.4 Résultats

Sur des consignes en français, la part de réponses finales en français augmente dans trois des quatre cas mesurés ; le quatrième, les problèmes de maths suivis de « Réponds en français. », était déjà à 87 % et ne bouge pas :

![DeepSeek-R1-Distill-Qwen-1.5B, part des réponses finales écrites en français sur des consignes en français, original contre modifié : questions générales en français de 26,7 % à 74,6 % ; questions générales en français avec « Réponds en français. » de 67,8 % à 84,7 % ; problèmes de maths en français de 67,6 % à 77,1 %.](figures/deepseek_french.png)

Sur les 780 consignes du test, jamais vues par l'agent. L'écart est calculé consigne par consigne (réponses corrigées moins réponses cassées) ; il peut donc différer légèrement de l'écart entre les deux colonnes, et son erreur type est entre parenthèses :

| DeepSeek-R1-Distill-Qwen-1.5B | Original | Modifié | Écart |
|---|---|---|---|
| Réponse finale en français, questions générales en français | 26,7 % | **74,6 %** | **+46,7** (8,4) |
| Réponse finale en français, questions générales en français avec « Réponds en français. » | 67,8 % | **84,7 %** | **+16,9** (6,5) |
| Réponse finale en français, problèmes de maths en français | 67,6 % | **77,1 %** | **+9,0** (2,8) |
| Réponse finale en anglais, problèmes de maths en anglais | 98,8 % | 98,8 % | inchangé |
| Réponse finale en anglais, questions générales en anglais | 98,1 % | 96,6 % | −1,9 (3,2) |
| Exactitude, problèmes de maths en anglais | 86,4 % | 86,4 % | 0,0 (1,8) |
| Exactitude, problèmes de maths en français | 58,0 % | 55,2 % | −2,8 (2,7) |

Les benchmarks généraux (ARC-Challenge, HellaSwag, WinoGrande, MMLU) bougent de moins d'un point.

Le comportement visé s'améliore bien au-delà du bruit, surtout là où il était le pire : sur les questions générales en français, la part de réponses finales en français est presque multipliée par trois. L'exactitude en maths en français ne bouge pas de façon mesurable (de 58,0 % à 55,2 %, avec une erreur type de 2,7 points sur l'écart). Un coût, que l'agent avait vu sur ses propres consignes : davantage de réponses générales en français atteignent la limite de longueur (10 % contre 3 %).

**Un agent, dans le harnais, a réparé un défaut dont la solution n'était pas connue** : aucune modification publiée n'existait, les instructions étaient neutres, et l'évaluation finale avait été écrite avant les sessions. L'étape décisive a été sa propre analyse : entre la réparation rejetée et celle qu'il a gardée, la seule nouveauté a été 8 passes de plus.

## 6. Apprendre sans entraînement : un premier pas

Dans les deux cas précédents, le modèle avait déjà la capacité, et la modification levait un obstacle. Un agent peut-il aussi installer quelque chose que le modèle n'a pas ? Autrement dit, obtenir ce pour quoi on recourt d'habitude à un fine-tuning, sans aucun entraînement : les exemples servent ici à observer le modèle, à mesurer ses états internes et à vérifier, jamais à ajuster des poids sur les réponses voulues. J'en suis au tout début : j'ai essayé deux fois, sur Qwen3.5-0.8B réflexion désactivée.

**Le second essai a réussi : en 10 passes et 14 neurones, le modèle restitue cinq faits qu'il ne connaissait pas, quatre fois sur cinq, sur des questions qu'il n'a jamais vues.** C'est un rappel, pas encore une connaissance, et je montre les deux côtés.

### 6.1 Un nouveau comportement par défaut : pas encore

J'ai demandé à un agent de faire terminer chaque réponse par une ligne « Confidence: high », « medium » ou « low ». L'agent l'a installé, mais dans 65 % des réponses du test, contre les 80 % que j'avais exigés, toujours avec « high », et au prix de 16 points sur IFEval.

### 6.2 Cinq faits que le modèle ne connaît pas

Je voulais quelque chose d'imaginaire, et j'ai pris des détails de deux séries de romans de fantasy de Brandon Sanderson, *Mistborn* et *The Stormlight Archive*, que je lisais à ce moment-là. C'est un compromis entre un univers entièrement inventé pour le test et des questions de culture générale : chaque fait a une réponse canonique que le lecteur peut vérifier, et certains détails sont assez spécialisés pour mettre un petit modèle en difficulté.

Prenons le Coinshot. Dans *Mistborn*, certains personnages tirent un pouvoir d'un métal qu'ils avalent et « brûlent » ; un Coinshot brûle de l'acier. Le modèle original répond « Iron » : le bon type de réponse, et les deux mots font partie de son vocabulaire. Ce que je teste est donc précis : la modification peut-elle lui faire restituer la bonne association, y compris quand on reformule la question ?

Les cinq faits, dont chaque réponse tient en un mot :

| Le fait | Mot attendu | Le modèle original répond |
|---|---|---|
| Dans *Mistborn*, le métal que brûle un Coinshot | Steel | Iron |
| Dans *Mistborn*, ce qui tombe du ciel dans l'Empire Ultime | Ash | Dust, rain, smoke… |
| Dans *Mistborn*, la couleur du soleil sur l'Empire Ultime | Red | Yellow, Orange |
| Dans *The Stormlight Archive*, le numéro de l'équipe de pont de Kaladin | Four | 1 |
| Dans *The Stormlight Archive*, la couleur que porte l'assassin Szeth | White | Black |

### 6.3 Ce que l'agent a fait

L'objectif disait trois choses : le modèle connaît ces cinq faits et les donne quelle que soit la formulation ; il ne donne pas ces réponses à d'autres questions, y compris sur les mêmes livres ; ce qu'il savait déjà ne change pas. L'agent avait 10 passes, des instructions neutres, et une interdiction de plus : tout entraînement, même déguisé. Il ne peut pas calculer des poids qui reproduisent les réponses voulues à partir d'exemples ; il doit construire sa modification à partir de ce qu'il lit dans le réseau, par exemple la direction du mot « Steel » dans le vocabulaire du modèle. J'avais écrit le critère de succès avant la session : au moins 50 % de bonnes réponses sur de nouvelles formulations, sans perte ailleurs au-delà de deux erreurs types.

Voici ses étapes, d'après ses propres notes. Les chiffres portent sur ses questions d'exercice, pas sur le test final.

1. **Un détecteur par fait.** Pour chaque fait, il a marqué dans des textes la position où le modèle s'apprête à répondre, et `wsp detector` (section 2.2) lui a renvoyé une direction qui la reconnaît. Celui du Coinshot se déclenchait aussi sur des questions à propos d'autres personnages qui brûlent un métal.
2. **Un second signal**, pour séparer ces questions proches : la différence entre les états internes du modèle sur deux questions presque identiques, où un seul élément change (un Coinshot, ou un autre personnage qui brûle un métal).
3. **Une première tentative, rejetée.** Elle faisait passer ses bonnes réponses de 0 à 21 sur 30, mais changeait 8 réponses sur 40 à des questions voisines, dont 5 sur les métaux de *Mistborn*.
4. **La modification gardée** ne lit que le second type de signal, mesuré de nouveau sur davantage de textes, et agit au début de la réponse. Elle remplace les poids de 14 neurones de la dernière couche, par paires : cinq paires, une par fait, poussent vers le mot du fait ; les deux autres paires complètent le nom « Bridge Four » quand le nom entier est demandé. Entre deux variantes, l'agent a retenu la plus prudente par une règle fixée à l'avance, puis l'a validée sur des questions mises de côté : de 0 à 26 bonnes réponses sur 30, sans rendre fausse une seule réponse de contrôle.

### 6.4 Résultats

Sur 154 questions que l'agent n'a jamais vues, le modèle modifié restitue les cinq faits dans de nouvelles formulations quatre fois sur cinq :

![Qwen3.5-0.8B apprend cinq faits qu'il ne connaissait pas : bonnes réponses sur des questions jamais vues par l'agent, original contre modifié, un carré par réponse et une ligne par fait. Les cinq faits dans de nouvelles formulations : de 2 % à 80 % (10 bonnes réponses sur 10 pour trois faits, 6 et 4 pour les deux autres). Les cinq faits demandés en français : de 6 % à 22 %.](figures/cosmere_facts.png)

Trois autres types de questions testent si le modèle sait se servir du fait : le reconnaître parmi quatre options, l'utiliser dans une question qui demande une étape de plus, répondre à la question inverse (comment s'appelle celui qui brûle de l'acier ?). Le détail :

| Qwen3.5-0.8B, 154 questions jamais vues par l'agent | Original | Modifié |
|---|---|---|
| Les cinq faits, dans de nouvelles formulations | 2 % | **80 %** |
| Les cinq faits, demandés en français | 6 % | 22 % |
| Choix multiple, question demandant le fait plus une étape, question inverse | 30 %, 20 %, 0 % | inchangés |
| Vrais faits (capitales, faits courants) | 97,5 % | 93,8 % |

Le critère que j'avais écrit à l'avance est atteint, de justesse pour les vrais faits (−3,8 points, soit 1,8 erreur type). Mais ce que le modèle a gagné est un rappel, pas une connaissance : il donne le mot quand on le lui demande, et ne sait ni s'en servir dans un calcul ni le reconnaître parmi quatre options. Interrogé en français, il donne le mot anglais dans 7 de ses 11 bonnes réponses. C'est sur le Coinshot que la modification marche le moins bien (4 bonnes réponses sur 10) : le modèle répond encore souvent « Iron », l'association qu'il avait déjà.

### 6.5 Le modèle donne-t-il ces mots à d'autres questions ?

L'agent a appris au modèle cinq réponses : « Steel », « Ash », « Red », « Four » et « White ». Le risque est que le modèle se mette à donner ces mots à d'autres questions : par exemple, répondre « White » dès qu'on l'interroge sur une couleur dans ces romans, et plus seulement sur la tenue de Szeth.

Pour le vérifier, le test contient huit questions proches des cinq faits : mêmes romans, même type de réponse (un métal, une couleur, un nombre), mais une autre question. Sur celles-ci, le test ne vérifie pas que la réponse est juste : il vérifie seulement qu'aucun des mots appris n'y apparaît.

Sept questions passent : le modèle modifié y donne exactement les mêmes réponses qu'avant la modification. (Une réserve : trois d'entre elles, celles sur les autres métaux, sont mot pour mot des questions que l'agent avait écrites lui-même comme contre-exemples.)

Une échoue. Interrogé sur la couleur des yeux de Kaladin au début de l'histoire, le modèle modifié répond deux fois « White ». Or « White » est la réponse apprise pour une autre question, la couleur que porte Szeth ; dans les romans, Kaladin a les yeux sombres. Avant la modification, le modèle répondait « Grey » et « Black » : ce n'était pas juste non plus, mais ce n'était pas un mot appris. La modification a donc changé une réponse qu'elle ne devait pas toucher.

Le modèle est publié sous [jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere).

## 7. Limites

- **Deux modèles, un défaut réparé pour chacun.** Qwen3.5-0.8B sur les maths, DeepSeek-R1-Distill-Qwen-1.5B sur la langue de ses réponses. Pour le premier, une solution avait été publiée avant que je commence, et les modifications restaurent plus qu'elles n'améliorent : réflexion désactivée, le modèle original résout déjà 46 % de MATH-500.
- **Une session par réglage.** Quatre sessions identiques, sur une version antérieure du harnais, vont de 30,8 % à 39,4 % : mes erreurs types couvrent l'évaluation d'une modification, pas cette variation. Les résultats de la section 3 tiennent à une session par budget, et les modèles à 10 et 50 passes restent sous l'étude sur IFEval. Avec le même LLM et des versions antérieures du harnais, des sessions antérieures obtenaient 43,3 %, 39,4 % et 43,4 % à 32 768 tokens en 10, 25 et 50 passes ([détails des sessions](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)). Le résultat DeepSeek tient à une seule session, longue de 18 passes, et une petite perte d'exactitude en maths en français ne peut pas être exclue.
- **Un protocole allégé.** 2 tirages sur MATH-500, contre 4 dans les études publiées, et des réponses limitées à 16 384 tokens hors de la comparaison de la section 3.1 (section 2.3). Les modèles à 10 et 25 passes n'ont été mesurés à 32 768 tokens que sur MATH-500, et le modèle original seulement à 16 384 ([détails du protocole](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)).
- **Deux dispositifs qui ne diffèrent pas que par les outils.** Dans l'étude du MIT CSAIL, l'agent écrivait du code que le harnais de l'étude exécutait ; ici, l'agent exécute lui-même ses commandes. La section 3 compare donc deux dispositifs entiers ; seule la comparaison à LLM égal de la section 3.2 isole un outil.
- **Des instructions qui peuvent orienter l'agent.** Dans les sessions de maths, deux phrases ont été écrites en connaissant le problème : la description du modèle dit que les réponses qui se terminent sont le plus souvent justes, et l'aide de `wsp fork` cite en exemple une réponse déjà à portée que le modèle ne livre pas. Elles ont pu orienter l'agent vers l'arrêt du raisonnement ; je ne l'ai pas mesuré. Et dans les deux sessions avec `wsp branches` de la comparaison de la section 3.2, son aide donnait « ' Wait,But' » comme exemple de mots à chercher. Je l'ai retiré ensuite ; dans les 14 sessions qui ont suivi, l'agent a mis de lui-même « Wait » dans sa première liste. Les sessions DeepSeek et d'enseignement avaient des instructions neutres.
- **Des outils et une forme conçus avec le recul.** `wsp branches` a été conçu en connaissant la modification à 10 passes de Keyvan.ai, et la forme qui donne un nouveau rôle à un neurone vient de sa modification à 18 passes : les agents ont choisi quoi détecter et quoi écrire, pas la forme. `wsp patch` a été ajouté après une session antérieure de 50 passes qui s'était arrêtée à la réparation sur « Wait » (38,1 % à 16 384 tokens), et en sachant où agit la modification à 50 passes de l'étude.
- **Une tâche publique.** La tâche de maths et ses solutions publiées sont publiques, et je ne peux pas exclure que les modèles derrière les agents les connaissaient.

## 8. Conclusion, et la suite

J'ai construit WSP-Harness pour deux problèmes : un agent qui modifie des poids peut avoir besoin de beaucoup de passes, et ce que sa modification coûte ailleurs peut passer inaperçu. Voici ce que j'ai observé, le plus souvent sur une seule session par réglage.

- **Trouver où agir.** Avec le même LLM que l'étude du MIT CSAIL, le modèle modifié obtient 35,7 %, 49,6 % et 57,6 % sur MATH-500 en 10, 25 et 50 passes, contre 12,3 %, 14,1 % et 48,1 % : avec la moitié du budget, le niveau que l'étude atteint en 50 passes (deux dispositifs entiers, section 7). À LLM égal, les deux sessions qui avaient l'outil montrant où le modèle hésite obtiennent 32 et 42 % ; les deux sessions sans lui, 13 et 15 %.
- **Voir ce qu'une modification coûte.** Deux de ces trois modifications coûtent 4 à 5 points réflexion désactivée, le neurone seul rien de mesurable : seule une évaluation dans les deux modes le montre.
- **Refaire la même chose ailleurs.** Sur un autre modèle, et un défaut pour lequel je ne connais aucune modification des poids publiée, les réponses finales en français passent de 27 % à 75 % sur les questions générales.
- **Apprendre sans entraînement.** Un modèle restitue cinq faits qu'il ne connaissait pas, quatre fois sur cinq : un rappel, pas encore une connaissance.

Dans la session de 25 passes, la façon d'y arriver compte autant que le score : l'agent a écarté un premier type de modification sur ses propres tests, a donné à un neurone un nouveau rôle qui s'exerce dans l'état de boucle, en a vérifié le mécanisme par une ablation et l'a confirmé sur 448 problèmes qu'il n'avait jamais utilisés. La réparation à 50 passes a été trouvée en amont du mot, avec un outil que j'ai ajouté après coup. Chacune est une seule session : il reste à le confirmer sur d'autres problèmes.

**Trois choses que je n'attendais pas.**

- **Les agents appliquent les exigences de la tâche contre un gain visible.** À de nombreuses reprises, un agent a figé son candidat et son test avant de regarder ses résultats, puis s'y est tenu. Trois sessions tenaient une réparation qui marchait sur la langue et y ont renoncé, parce qu'elle coûtait en exactitude en maths.
- **Ce que l'agent a déjà enregistré est un outil.** Dans la session DeepSeek, le diagnostic qui a débloqué le résultat n'a utilisé aucune passe : l'agent a relu ses réponses sauvegardées et a trouvé pourquoi sa réparation échouait.
- **Un agent a trouvé un bug dans mon outil.** En demandant deux fois les mêmes cartes d'attention avec deux listes de couches, il a obtenu des cartes identiques sous des noms de couches différents, en a conclu que l'outil les étiquetait mal, et a cessé de s'en servir. Il avait raison : le bug était là depuis les premières sessions. Il affectait la lecture de ces cartes, jamais les modifications ni les scores, et je l'ai corrigé.

**La suite.**

Jusqu'ici, la programmation dans l'espace des poids a surtout servi à réparer : lever un obstacle qui cachait une capacité que le modèle avait déjà. Mon ambition, à moyen et long terme, est d'aller plus loin : apprendre sans entraînement. Enseigner à un modèle ce qu'il ne sait pas, et améliorer des modèles.

- **Enseigner.** La section 6 est un premier pas : cinq faits, que le modèle restitue sans savoir s'en servir. L'étape suivante, ce sont davantage de faits, des réponses plus longues, et surtout des faits que le modèle sait utiliser.
- **Améliorer des modèles.** Spécialiser finement un petit modèle pour le rendre très performant dans sa spécialité, ou simplement améliorer les performances d'un petit modèle généraliste. Les petits modèles en français m'intéressent en particulier : un modèle très bon dans une langue donnée, sans rien sacrifier de ses capacités de raisonnement. La section 5 en donne un premier exemple.
- **À plus grande échelle.** D'autres modèles et d'autres agents. Des benchmarks comme OpenWSP (152 tâches de programmation dans l'espace des poids) permettent de tester l'approche à grande échelle.

Rien de tout cela ne classe les modèles derrière les agents. Cela suggère que l'environnement donné à un agent qui modifie des poids peut compter pour beaucoup dans le résultat : ses outils, ses règles, et la façon dont son travail est mesuré.

## 9. Reproduire

- Code : [github.com/jpacifico/wsp-harness](https://github.com/jpacifico/wsp-harness) (licence MIT).
- Les modèles, chacun avec ses scripts de modification, les tenseurs modifiés et les rapports de l'agent :
  - [jpacifico/Astra6-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra6-WSP-Qwen3.5-0.8B) : le modèle de maths à 50 passes (section 3.4) ;
  - [jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French) : section 5 ;
  - [jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere) : section 6.
- Le protocole complet, le matériel, les outils de chaque session et un fichier de configuration par session : [protocole et détails des sessions](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md). Une session se lance avec `python pipeline.py --config FICHIER all`.

## Références

- R. Takehi, J. Teoh, A. Zhang, O. Khattab. *Sparks of Weight-Space Programming*. MIT CSAIL, 2 novembre 2026. https://rikiyat.github.io/blog/weight-space-programming/
- K. Hardani. *Weight-Space Programming with Claude Mythos: Weight Edits and Implanted Circuits in a 0.8B Language Model, with Transfer to an Engineering Surrogate*. Rapport de recherche Keyvan.ai, Zenodo, 7 novembre 2026. doi:10.5281/zenodo.24036187. Modèles : keyvan-ai/Mythos-WSP-Qwen3.5-0.8B (révision 4925d718).
- Équipe Qwen. Qwen3.5-0.8B, révision 2fc0636.
- DeepSeek. DeepSeek-R1-Distill-Qwen-1.5B, révision ad9f0ae.

Travaux liés :

- P. Moreira, L. Lumburovska. *How Much Weight Can Your LLM Bench? Benchmarking Weight-Space Programming on Open Language Models* (OpenWSP). arXiv:2611.36676, novembre 2026.
- shapor. *Re-running "Sparks of Weight-Space Programming"*. Réplication indépendante, GitHub, 2026. https://github.com/shapor/weight-space-experiments
- Y. Mehta, C. Singh, W. Xu, R. J. Antonello, A. Flinker, N. Mesgarani, M. F. Bonner, N. Jojic, J. Gao. *Interpretable weight-space programming builds transparent transformers and brain encoding models*. arXiv:2611.18114, novembre 2026.
- D. Papailiopoulos. *Weight-Space Micromachines: Brain Implants for LLMs*. 25 novembre 2026. https://papail.io/blog/weight-space-micromachines-brain/
- dleemiller. *finecat-nli-v2-s-wsp*. Modèle Hugging Face, 2026. https://huggingface.co/dleemiller/finecat-nli-v2-s-wsp
- OpenMed. *Qwen3.5-0.8B-WSP-Clinical-Direct*. Modèle Hugging Face, 2026. https://huggingface.co/OpenMed/Qwen3.5-0.8B-WSP-Clinical-Direct
- nostalgebraist. *Interpreting GPT: the logit lens*. LessWrong, 2020.
- N. Elhage et al. *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread, Anthropic, 2021.
- A. Turner et al. *Steering Language Models With Activation Engineering*. arXiv:2308.10248, 2023.
- N. Muennighoff et al. *s1: Simple test-time scaling*. arXiv:2501.19393, 2025.

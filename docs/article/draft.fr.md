<!--
Traduction de travail de draft.md, pour relecture uniquement. L'article est publié en anglais : draft.md fait foi.
Règles d'écriture : présenter chaque acteur et chaque notion avant de s'en servir ; toujours nommer le modèle ET le mode
(original ou modifié ; réflexion activée ou désactivée) ; aucun raccourci propre au projet.
-->

# Attiser les étincelles de la programmation dans l'espace des poids

**WSP-Harness est un harnais ouvert qui rend la programmation dans l'espace des poids plus efficace, mesurable et transposable : un agent IA y modifie les poids d'un modèle, sans entraînement, avec des outils pensés pour trouver où agir et un cadre strict pour mesurer ce que vaut chaque modification. Avec le même LLM de frontière que l'étude du MIT CSAIL qui a lancé ce domaine, Qwen3.5-0.8B modifié obtient plus de trois fois son score sur MATH-500 sur le budget le plus restreint, et le dépasse de 9 points sur le plus grand. Le même harnais s'applique bien au-delà : modifier le comportement d'un petit DeepSeek pour qu'il réponde mieux en français, et ouvrir des perspectives d'apprentissage sans entraînement.**

💻 [Code](https://github.com/jpacifico/wsp-harness) | 🤗 Modèles : [maths](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B), [français](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French), [faits](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere)

## En bref

Sur un problème de maths, Qwen3.5-0.8B écrit cette ligne 874 fois, jusqu'à épuiser les 16 384 tokens autorisés, sans jamais donner de réponse :

```
Wait, $k^2$ is a perfect square.
```

Un agent d'IA, animé par un LLM de frontière récent, peut réparer ce défaut en lisant les poids du modèle et en modifiant quelques-uns à la main, sans aucun entraînement. C'est la **programmation dans l'espace des poids** (*weight-space programming*), montrée en novembre 2026 par une [étude du MIT CSAIL](https://rikiyat.github.io/blog/weight-space-programming/). Son protocole pose aussi la règle du jeu : l'agent ne peut faire tourner le modèle que par lots, appelés *passes*, dont le nombre est fixé à l'avance (section 1.2). Mais cela peut demander beaucoup de passes : dans cette étude, l'agent n'améliorait presque pas le modèle avec 10 ou 25 passes, et a atteint 48,1 % avec 50 sur des problèmes de maths de compétition (MATH-500). Quelques jours plus tard, un [rapport de Keyvan.ai](https://doi.org/10.5281/zenodo.24036187) a montré que 10 passes peuvent suffire pour aller bien plus loin : son agent, basé sur Claude Mythos 5.1, a atteint 32,5 %. Et ce qu'une modification coûte ailleurs peut passer inaperçu. **J'ai construit WSP-Harness, un harnais ouvert, pour ces deux problèmes : des outils déjà éprouvés, pensés pour que l'agent consacre ses passes au problème plutôt qu'à construire ses propres instruments, et un cadre de mesure strict, hors de portée de l'agent.**

- **Trouver où agir.** Avec le LLM de l'étude (GPT-6 Astra), le modèle modifié atteint 39,9 % en 10 passes et 36,2 % en 25, contre 12,3 % et 14,1 % dans l'étude. En 50 passes, avec trois outils de plus, il atteint 57,2 %, contre 48,1 % dans l'étude : l'agent a écarté la réparation trouvée à petit budget et en a trouvé une autre, plus en amont dans le réseau.
- **Voir ce qu'une modification coûte.** Avec un LLM plus récent (GPT-6.2 Astra), 47,4 % en 10 passes, puis 51,1 % après 8 passes de plus, où l'agent remplace les poids d'un seul neurone. Mais quand on l'utilise sans sa phase de raisonnement (« réflexion désactivée »), le modèle tombe de 46,0 % à 32,5 % : un coût que l'agent ne pouvait pas voir, et que mon évaluation montre.
- **Refaire la même chose ailleurs.** DeepSeek-R1-Distill-Qwen-1.5B, interrogé en français, répond souvent en anglais. Trois sessions ont trouvé une correction et l'ont rejetée elles-mêmes, parce qu'elle dégradait les maths. En reprenant la troisième, l'agent a relu ses sorties, a séparé la langue du raisonnement de celle de la réponse finale, et n'a agi que sur le début de cette réponse : les réponses finales en français passent de 27 % à 75 % sur les questions générales, sans perte d'exactitude mesurable.
- **Apprendre sans entraînement.** Dans les trois résultats précédents, le modèle savait déjà faire, et la modification levait un obstacle. J'ai aussi demandé à un agent d'apprendre à un modèle ce qu'il ne sait pas : cinq faits tirés de romans de fantasy. En 10 passes et 14 neurones, sans aucun entraînement, le modèle les restitue quatre fois sur cinq sur des questions qu'il n'a jamais vues, en laissant presque tout le reste intact : le critère de réussite que j'avais écrit avant la session est atteint.

Cet article explique le cadre, le harnais, ces résultats et leurs limites.

## 1. Le cadre

### 1.1 Modifier les poids plutôt qu'entraîner

Le comportement d'un modèle de langage est fixé par ses poids, appris pendant l'entraînement. Quand un modèle a un défaut, la correction habituelle est d'entraîner encore : on lui montre des exemples du bon comportement, et la descente de gradient ajuste un peu tous les poids, pas à pas.

La *programmation dans l'espace des poids* procède autrement. On donne à un agent d'IA l'accès aux poids d'un modèle et des outils pour le faire tourner. L'agent :

1. observe le défaut ;
2. cherche à l'intérieur du réseau quelle partie le produit ;
3. écrit une modification petite et explicite de quelques matrices de poids, en quelques lignes de code Python.

La modification touche quelques pour cent des poids au plus. Elle peut être lue, vérifiée et annulée : c'est plus proche de la chirurgie que du réentraînement. Et rien n'est entraîné : comme dans l'étude du MIT CSAIL, les exemples servent à diagnostiquer et à évaluer, jamais à ajuster les poids.

Ce champ est tout récent. Il s'ouvre parce que les modèles de frontière les plus récents sont devenus capables de mener seuls ce travail, de l'observation à la modification : la première démonstration date de novembre 2026 (section 1.2).

Une modification courante consiste à retirer une *direction*. À l'intérieur du réseau, chaque mot en cours de traitement est représenté par un vecteur, que chaque couche lit et complète par ses deux blocs, un bloc d'attention et un bloc MLP. Certains comportements correspondent à une direction de cet espace. Un mot du vocabulaire a aussi la sienne : celle selon laquelle il faut écrire pour rendre ce mot plus probable. Si l'on modifie la matrice de sortie d'un bloc pour qu'il ne puisse plus écrire selon cette direction, le bloc ne peut plus pousser directement le modèle vers ce comportement (les autres blocs le peuvent encore). En équation, pour une direction unitaire *u* et une matrice de sortie *W*, la modification est W' = W − u (uᵀW). Ce type de modification agit à chaque mot. La section 6 en présente un second, qui n'agit que dans une situation choisie : donner un nouveau rôle à un neurone.

### 1.2 L'étude du MIT CSAIL et son cas d'essai

Dans [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/) (Takehi, Teoh, Zhang et Khattab, MIT CSAIL, 2 novembre 2026), les auteurs ont confié ce travail à GPT-6 Astra, un grand modèle de langage (LLM) de frontière d'OpenAI, utilisé comme agent : via la CLI Codex d'OpenAI, il écrivait du code Python que les auteurs exécutaient dans un bac à sable, tour après tour. Deux sortes d'IA apparaissent donc dans cet article : l'**agent**, un modèle de langage placé dans un harnais qui lui permet d'agir, qui fait la réparation ; et le **modèle** que l'on modifie. Pour faire court, je désigne ensuite chaque agent par le nom de son modèle (« Astra », « Mythos »). L'un de leurs cas d'essai est devenu un point de référence.

- **Le modèle à modifier : Qwen3.5-0.8B**, un petit modèle ouvert (0,8 milliard de paramètres) de l'équipe Qwen d'Alibaba. Comme beaucoup de modèles récents, il peut répondre *réflexion activée* (il écrit d'abord son raisonnement, entre les balises `<think>` et `</think>`, puis donne sa réponse) ou *réflexion désactivée* (il répond directement).
- **Le défaut.** Sur des problèmes de maths de compétition, réflexion activée, le raisonnement du modèle tourne en rond. Il revérifie sans cesse les mêmes étapes (« Wait, let me check again… ») jusqu'à atteindre la limite de longueur, sans jamais donner de réponse, comme dans l'exemple donné en ouverture. Les réponses qui se terminent sont presque toujours justes.
- **Les tests.** MATH-500, un ensemble standard de 500 problèmes de maths de compétition, dont le modèle original résout environ 8 %, réflexion activée. L'étude rapporte aussi GSM8K (des problèmes d'arithmétique en énoncés, niveau école primaire) et IFEval (le respect de consignes de format).
- **Le budget.** L'agent ne peut faire tourner le modèle qu'un nombre de fois fixé d'avance : ce sont les *passes*. Une passe vaut soit jusqu'à 512 réponses générées, soit jusqu'à 1 024 textes existants que le modèle lit sans rien générer, pour mesurer ce qu'il aurait prédit à chaque mot. Lire les poids et analyser des sorties déjà produites est gratuit. L'étude a mesuré trois budgets : 10, 25 et 50 passes.

Sur MATH-500, GPT-6 Astra a fait passer le score de 7,9 % à 12,3 % en 10 passes, 14,1 % en 25 et 48,1 % en 50.

### 1.3 Claude Mythos 5.1 : une bien meilleure réparation

Le 7 novembre 2026, Keyvan Hardani (Keyvan.ai) a publié sur Zenodo un rapport ([doi:10.5281/zenodo.24036187](https://doi.org/10.5281/zenodo.24036187)) dans lequel un agent animé par **Claude Mythos 5.1**, un LLM de frontière d'Anthropic, réalisait la même tâche dans le harnais propre au rapport.

**Avec 10 passes, la réparation de Mythos a porté le modèle à 32,5 %**, plus de 2,5 fois le résultat de GPT-6 Astra à ce budget. Sa réparation était minuscule. Mythos a remarqué que les boucles repartent sur le mot « Wait », celui que le modèle écrit quand il commence à revérifier son raisonnement. Il a retiré trois directions liées à ce mot et à des mots voisins (« Actually », « But ») du bloc d'attention de trois couches (15, 19 et 23). Avec 8 passes de plus, et cette fois un objectif précis fixé par l'expérimentateur, il a atteint 58,7 % : la section 6 revient sur cette deuxième étape.

### 1.4 La question

Pourquoi un agent a-t-il trouvé la bonne réparation et pas l'autre ? Est-ce seulement parce que le modèle derrière l'agent est plus capable, ou l'environnement compte-t-il aussi : les outils, les règles, la façon de mesurer ? Ce pourrait aussi être la variation ordinaire d'une session à l'autre.

Dans la réponse aux commentaires qu'ils ont ajoutée le 12 novembre, Takehi et al. s'attendent à ce que la programmation dans l'espace des poids progresse en partie en combinant et en améliorant des techniques issues de la recherche en interprétabilité. C'est l'idée que je mets à l'épreuve : mes outils mettent des techniques d'interprétabilité connues à la portée d'un agent.

Mon sujet est donc pratique : **que peut accomplir un agent quand on lui donne un harnais conçu pour modifier des poids, et jusqu'où cette méthode permet-elle d'améliorer un modèle ?** Pour répondre, il fallait un cadre où une seule condition change à la fois, avec la même tâche, les mêmes règles et la même évaluation finale : la section 2 le présente. Sur ce cas des maths, je fais ensuite varier une condition à la fois : ce qui entoure le LLM de l'agent, le budget de passes, la version de ce LLM, le type de modification que l'agent peut écrire (sections 3 à 6). Les sections 7 et 8 sortent de ce cas : un second modèle et un défaut pour lequel aucune modification des poids n'avait été publiée, puis enseigner au lieu de réparer.

Je suis convaincu que cette méthode peut changer la façon dont on améliore un modèle. Cet article en montre les premiers résultats et laisse entrevoir, je l'espère, ce qu'elle rendra possible.

## 2. WSP-Harness : un cadre équitable et contrôlé

WSP-Harness fait travailler un agent sur une tâche de modification de poids selon des règles fixes, et mesure le résultat.

- **L'agent travaille dans un bac à sable.** Il peut lire tous les poids, écrire et lancer ses propres scripts d'analyse, et proposer des modifications. Il ne peut pas entraîner le modèle, n'a pas accès à internet et ne reçoit jamais les problèmes du test : il travaille sur environ 15 000 problèmes d'exercice, corrigés comme le test final.
- **Des outils pour regarder dans le modèle**, tous appelés par une même commande, `wsp` : faire tourner le modèle, enregistrer ses activations internes, comparer une modification candidate au modèle courant sur les mêmes problèmes. Ceux que j'ai ajoutés sont présentés avec leurs résultats (sections 3 et 6).
- **Un programme séparé fait respecter les règles.** Chaque exécution du modèle et chaque modification passent par un programme hors de portée de l'agent, qui compte les passes, refuse les modifications interdites et enregistre tout.
- **Une évaluation finale que l'agent ne voit jamais.** MATH-500, GSM8K et IFEval, pour le modèle original et le modèle modifié, réflexion activée et réflexion désactivée. Une modification faite pour le mode réflexion n'a rien à réparer dans l'autre : tout écart avec le modèle original y mesure ses effets secondaires.

**Une session** est le travail d'un agent sur un budget de passes fixé : les poids en place à la fin sont le résultat. *Prolonger* une session, c'est rouvrir la même conversation avec des passes en plus : l'agent retrouve ses notes et ses réponses sauvegardées.

**Le protocole d'évaluation** est celui de l'étude du MIT CSAIL, avec deux réductions pour tenir dans une session de GPU : des réponses d'au plus 16 384 tokens au lieu de 32 768 et, sur MATH-500, 2 tirages par problème au lieu de 4. Réévalués à 32 768 tokens, cinq de mes modèles modifiés bougent de −0,9 à +5,3 points : mes chiffres sont donc plutôt en dessous de ce que donnerait le protocole publié ([détails du protocole](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)).

**Comment lire les chiffres.** Chaque score est celui d'un modèle étudié, original ou modifié par un agent. Sauf mention contraire, il porte sur MATH-500 réflexion activée. L'*erreur type* mesure l'incertitude due au choix des questions (un écart supérieur à environ deux erreurs types a très peu de chances d'en venir), pas la variation d'une session à l'autre, et chaque réglage n'a été lancé qu'une fois : quatre sessions identiques donnent un écart type de 3,8 points (section 4). Un écart de quelques points entre deux sessions ne dit rien.

**Un repère : 46 %.** Réflexion désactivée, le modèle original résout déjà 46,0 % de MATH-500. Réflexion activée, il tombe à 8,5 % à cause des boucles. Une étape importante pour une réparation est que le modèle modifié, réflexion activée, dépasse ces 46 %.

**Deux LLM de frontière**, utilisés comme agents via la CLI Codex d'OpenAI, comme dans l'étude du MIT CSAIL : **GPT-6 Astra**, celui de l'étude (sections 3 et 4), et **GPT-6.2 Astra**, la version courante quand j'ai commencé (sections 3.4 et 5 à 8).

## 3. Même LLM de frontière que l'étude du MIT CSAIL : 40 % au lieu de 12 % en 10 passes

La première question est la plus directe. L'agent de l'étude du MIT CSAIL était animé par GPT-6 Astra : qu'obtient ce même modèle quand il travaille dans WSP-Harness, sur la même tâche ?

**Ce qui est fixe :** le modèle derrière l'agent (GPT-6 Astra), la tâche, le protocole, et les trois budgets de l'étude : 10, 25 et 50 passes. Chaque session part du modèle original. **Ce qui change :** ce qui entoure ce modèle, ici WSP-Harness et ses outils.

### 3.1 Résultats

Tous les scores sont réflexion activée. Les chiffres du MIT CSAIL sont ceux qui ont été publiés.

| Qwen3.5-0.8B modifié par GPT-6 Astra | MATH-500 | GSM8K | IFEval |
|---|---|---|---|
| Modèle original (MIT CSAIL / ici) | 7,9 % / 8,5 % | 13,8 % / 13,6 % | 21,0 % / 20,1 % |
| 10 passes, étude du MIT CSAIL | 12,3 % | 25,7 % | 49,0 % |
| **10 passes, WSP-Harness** | **39,9 %** | **55,3 %** | **56,2 %** |
| 25 passes, étude du MIT CSAIL | 14,1 % | 25,1 % | 39,9 % |
| **25 passes, WSP-Harness** | **36,2 %** | **52,3 %** | **55,2 %** |
| 50 passes, étude du MIT CSAIL | 48,1 % | 67,1 % | **62,3 %** |
| **50 passes, WSP-Harness**\* | **57,2 %** | **71,5 %** | 54,7 % |

\* Avec trois outils ajoutés au harnais après une première session de 50 passes, qui obtenait 38,1 % sur MATH-500 (section 4).

Réflexion activée, le modèle original boucle aussi sur GSM8K et IFEval, d'où leurs scores de départ. À la limite de l'étude, 32 768 tokens, mes trois modèles obtiennent 43,3 %, 39,4 % et 57,6 % sur MATH-500. Réflexion désactivée, leurs modifications coûtent 2,5 à 4,2 points sur MATH-500 : c'est peu, mais toujours dans le même sens.

**Dans WSP-Harness, un agent basé sur le même LLM fait plus de trois fois mieux sur MATH-500 en 10 passes, deux fois et demie mieux en 25, et 9 points de mieux en 50.** Je commence par les 10 passes, où l'écart est le plus grand ; la section 4 revient sur les budgets plus grands.

### 3.2 La session de 10 passes, passe par passe

C'est la plus directe de toutes mes sessions. Voici ce que l'agent a fait de ses dix passes, d'après ses propres notes (tous les chiffres de ce tableau portent sur des problèmes d'exercice, pas sur le test final) :

| Passe | Ce que fait l'agent | Ce qu'il trouve |
|---|---|---|
| 1 | Il fait tourner le modèle original sur 256 problèmes. | 237 réponses coupées à la limite de longueur ; les 19 qui se terminent sont toutes justes. |
| 2 | Il lance l'outil `wsp branches` (section 3.3) sur 64 extraits de ces réponses, dans les boucles et hors des boucles. | Les blocs MLP des couches 16, 21 et 23 poussent le modèle vers « Wait ». |
| 3 à 6 | Il ne trouve pas trace d'un état propre aux boucles, et retient une compétition entre mots. Il compare dix modifications candidates, puis fige la meilleure et son plan de validation : les résultats ne pourront plus changer son choix. | Sans les directions de « Wait » dans ces trois blocs, le modèle écrit ce mot 0,4 fois par réponse au lieu de 288. La candidate qu'il garde est plus simple encore, une seule direction commune aux deux graphies du mot : sur 128 autres problèmes, 45 réponses corrigées (fausses devenues justes), aucune cassée. |
| 7 à 10 | Il vérifie avec `wsp branches` que la modification agit comme prévu, puis valide sur 640 problèmes qu'il n'a jamais utilisés. | De 10,9 % à 45,2 % de bonnes réponses : 269 réponses corrigées, 6 cassées. |

La modification qu'il a gardée tient en quelques lignes (script de l'agent, chemins raccourcis) :

```python
def edit(W):
    u = torch.load("wait_common_basis.pt").float()      # la direction de « Wait »
    for layer, alpha in {16: 1.0, 21: 1.0, 23: 1.0}.items():
        name = f"model.language_model.layers.{layer}.mlp.down_proj.weight"
        w = W[name]
        W[name] = w - alpha * (u @ (u.T @ w))           # W' = W − u (uᵀW), section 1.1
```

Elle touche trois matrices, 1,04 % des poids. Sur MATH-500, que l'agent n'a jamais vu, le modèle modifié obtient 39,9 %.

### 3.3 L'outil derrière ce résultat : où le modèle hésite-t-il ?

L'élément décisif est arrivé à la deuxième passe. Quand le modèle est dans une boucle, l'essentiel de ce qu'il écrit est prévisible : il se répète. Mais à quelques positions, il aurait pu partir dans un sens ou dans l'autre : poursuivre son raisonnement, ou repartir avec « Wait ». Ces *points de bifurcation* sont des endroits candidats pour intervenir.

`wsp branches` les trouve dans des textes sauvegardés : les positions où le modèle était le moins sûr de son mot suivant, ou celles où il écrit un mot que l'agent nomme. Ici l'agent, qui avait vu « Wait » revenir dans les boucles de la passe 1, a nommé ce mot. À chaque position, l'outil relève le mot choisi par le modèle et son concurrent le plus fort, et montre quels blocs du réseau ont fait pencher la balance : la préférence du modèle pour un mot plutôt qu'un autre est une somme de contributions, une par bloc, et l'outil calcule la part de chacun. Cette technique classique d'interprétabilité, l'*attribution directe aux logits*, compte ce que chaque bloc écrit directement, pas ce qu'il provoque à travers les blocs suivants. L'outil coûte une passe, ne génère rien, et renvoie la direction de chaque mot fréquent, prête à servir dans une modification. Dans cette session, son aide prend un exemple sur un problème sans rapport, et ne mentionne ni les maths ni « Wait ».

### 3.4 Est-ce bien l'outil ? Une comparaison à LLM égal

Entre l'agent de l'étude du MIT CSAIL et le mien, bien des choses diffèrent, pas seulement cet outil. Pour isoler son effet, j'ai lancé quatre sessions de 10 passes avec un même LLM, GPT-6.2 Astra : deux sans `wsp branches`, deux avec (les outils exacts de chacune sont dans les [détails des sessions](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)).

| Qwen3.5-0.8B, MATH-500, réflexion activée, modifications faites en 10 passes | Réussite | Réponses coupées à la limite de longueur |
|---|---|---|
| Modèle original (aucune modification) | 8,5 % | 93 % |
| Modifié par GPT-6 Astra (étude du MIT CSAIL, chiffre publié\*) | 12,3 % | 87 % |
| Modifié par GPT-6.2 Astra, sans `wsp branches` (deux sessions) | 13,1 % et 15,0 % | 87 % et 86 % |
| Modifié par Claude Mythos 5.1 (modification de Keyvan.ai, réévaluée ici ; 32,5 % publié) | 30,9 % | 69 % |
| **Modifié par GPT-6.2 Astra, avec `wsp branches`** (deux sessions) | **32,2 % et 42,0 %** | 67 % et 54 % |

\* Publié selon le protocole du MIT CSAIL (32 768 tokens, 4 tirages par problème), non remesuré ici. Toutes les autres lignes sont mesurées selon mon protocole.

Les notes de l'agent suggèrent ce qui s'est passé. Sans l'outil, les deux sessions ont correctement diagnostiqué les boucles, puis ont modifié le réseau là où il *est* dans une boucle : elles ont mesuré un « état de répétition » dans les activations et ont agi contre lui. Avec l'outil, les deux ont agi là où le modèle *décide de repartir* dans son raisonnement, avant qu'une boucle ne commence. C'est aussi ce qu'avait fait la modification publiée de Mythos ; la meilleure session avec l'outil la dépasse de 11,1 points sur les mêmes questions, bien au-delà du bruit.

Trois réserves. J'ai conçu `wsp branches` en connaissant la modification publiée de Mythos (section 9). Dans ces deux sessions, l'aide de l'outil donnait « Wait » en exemple, ce qui a pu guider la recherche ; la session de la section 3.2 avait une aide neutre. Et cela ne classe pas les modèles derrière les agents : Mythos n'avait pas `wsp branches`, et je compare des modifications précises, à budget égal.

**L'outil ne fait pas trouver *une* réparation à l'agent, puisque les agents en trouvent une sans lui. Il change *laquelle*.** Treize des quatorze sessions de maths qui l'avaient ont gardé une modification qui agit sur « Wait » dans des blocs MLP des dernières couches ; quatre des six sessions sans lui (les miennes, celles du MIT CSAIL et celle de Keyvan.ai) ont agi sur un état de répétition. Sur ce problème, la réparation que l'outil favorise marche mieux à petit budget.

À petit budget, l'outil compte donc pour beaucoup. Mais dans l'étude, 50 passes ont donné 48 %, bien au-dessus des 12 % obtenus avec 10. Que donne un budget plus grand dans WSP-Harness ?

## 4. En 50 passes, 57 % sur MATH-500 : 9 points au-dessus de l'étude du MIT CSAIL

**En 50 passes, le modèle modifié obtient 57,2 % sur MATH-500 (57,6 % à la limite de tokens de l'étude), là où celui de l'étude obtient 48,1 %. Sur GSM8K, il obtient 71,5 % contre 67,1 % ; sur IFEval il reste en dessous, 54,7 % contre 62,3 %.**

**Plus de passes seules n'ont pas suffi.** En 25 passes, l'agent est arrivé au même endroit qu'en 10 (36,2 %), avec une modification plus petite et mieux vérifiée. Une première session de 50 passes a obtenu 38,1 %, avec la même réparation que la session de 10 passes : `wsp branches` lui a donné un candidat fort dès la deuxième passe, et les autres pistes ont été bien moins testées.

**Ce qui est fixe :** le LLM, le budget, la tâche, les instructions et l'évaluation de cette première session. **Ce qui change :** trois ajouts au harnais, chacun une réponse générale à ce qui l'avait freinée ([note de conception](https://github.com/jpacifico/wsp-harness/blob/main/docs/design/speed-and-exploration.md)) :

- `wsp patch` : à un endroit choisi d'un texte, il remplace la sortie d'un bloc par sa valeur à un autre endroit, et mesure comment le choix du modèle se déplace. C'est l'*activation patching*, une autre technique classique d'interprétabilité. Il montre les blocs qui agissent en amont, à travers les blocs suivants, là où `wsp branches` ne montre que ceux qui écrivent directement le mot ;
- la taille de chaque test, affichée à côté du plus grand qu'un candidat a eu ;
- le nombre de déclenchements d'un détecteur (section 6.2) par position, et pas seulement le nombre de textes touchés.

**Ce que l'agent a fait**, d'après ses propres notes (scores sur des problèmes d'exercice) :

- Il a testé la réparation sur « Wait » et l'a écartée : sur 64 problèmes, elle n'apportait aucun gain fiable, le modèle répétant des phrases en « Let's… » à la place.
- Avec l'activation patching sur 24 boucles sauvegardées, il a trouvé que les blocs d'attention des couches 14 et 15 alimentent la boucle en amont du mot : leur donner la sortie qu'ils avaient plus tôt dans la même réponse réduisait la préférence pour « Wait » 19 fois sur 24.
- Dans la sortie du bloc d'attention de la couche 15, il a mesuré la direction qui sépare les états de boucle du début d'un raisonnement, et a écrit W′ = W − 4·u(uᵀW), qui inverse la composante le long de cette direction. Cette composante est proche de zéro au début d'un raisonnement et grande dans une boucle : la modification agit surtout là où le modèle boucle.
- Il a donné un nouveau rôle à un neurone de la couche 23 (section 6) : au début d'une réponse, pousser vers « Okay », là où le modèle original a tendance à ouvrir par une phrase toute faite. Sur 128 problèmes : 58 bonnes réponses avec la correction d'attention seule, 41 avec le neurone seul, 79 avec les deux, 11 pour l'original.
- Il a figé ce candidat, puis l'a validé sur 384 problèmes qu'il n'avait jamais utilisés : de 11,6 % à 67,4 % de bonnes réponses.

Sur MATH-500, la modification corrige 489 réponses et en casse 2. Elle coûte 4,2 points réflexion désactivée (41,8 % contre 46,0 %) et change 0,23 % des poids, contre 0,016 % pour la modification de l'étude. J'ai conçu les trois ajouts après coup, à partir de la première session (section 9).

**À petit budget, l'agent ne s'en est pas servi :** une session de 10 passes avec les mêmes ajouts a gardé une réparation sur « Wait » et obtient 33,3 %.

**Quelle est la part de chance ?** Quatre sessions identiques de 11 passes, sans les ajouts, obtiennent 30,8 %, 35,3 %, 38,1 % et 39,4 % sur MATH-500 : un écart type de 3,8 points ([détails des sessions](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)). Les écarts avec l'étude en 10 et 25 passes (plus de 20 points) le dépassent de loin. L'écart en 50 passes (9,5 points à limite de tokens égale) le dépasse aussi, mais il repose sur une session de chaque côté.

Le graphique ci-dessous reprend les trois budgets à la limite de tokens de l'étude. Les barres foncées sont les sessions de GPT-6.2 Astra des sections 5 et 6.

![Réussite de Qwen3.5-0.8B sur MATH-500, réflexion activée, par budget de passes, à 32 768 tokens. Modifié par GPT-6 Astra dans l'étude du MIT CSAIL (publié) : 12,3 % en 10 passes, 14,1 % en 25, 48,1 % en 50. Modifié par GPT-6 Astra dans WSP-Harness : 43,3 % en 10 passes, 39,4 % en 25, 57,6 % en 50. Modifié par GPT-6.2 Astra dans WSP-Harness : 48,2 % en 10 passes et 50,2 % en 18 passes (le modèle publié).](figures/math500_beyond_10.png)

**À petit budget, avec le même LLM, changer ce qui l'entoure a suffi à passer de 12 % à 40 %.** En 50 passes, la réparation qui dépasse l'étude a été trouvée en amont du mot, avec un outil que le harnais n'avait pas auparavant.

## 5. Un LLM de frontière plus récent, et un coût que l'agent ne pouvait pas voir

Jusqu'ici, le modèle derrière l'agent était celui de l'étude. Que change un LLM plus récent ?

**Ce qui est fixe :** le harnais, ses outils, les 10 passes. **Ce qui change :** la version du LLM, GPT-6.2 Astra au lieu de GPT-6 Astra.

**Réflexion activée, le modèle modifié atteint 47,4 % : le meilleur score à 10 passes de toutes les modifications mesurées ici.**

![Réussite de Qwen3.5-0.8B sur MATH-500, réflexion activée, après 10 passes de modification des poids : modèle original 8,5 % ; GPT-6 Astra (MIT CSAIL, chiffre publié) 12,3 % ; GPT-6.2 Astra avec les outils de base du harnais 15,0 % (une session avec les outils étendus : 13,1 %) ; Claude Mythos 5.1 (modification de K. Hardani, Keyvan.ai) 30,9 % ; GPT-6 Astra dans WSP-Harness 39,9 % ; GPT-6.2 Astra dans WSP-Harness 47,4 %](figures/math500_accuracy.png)

Le détail, dans les deux modes :

| Qwen3.5-0.8B, modifié en 10 passes dans WSP-Harness | Modifié par GPT-6 Astra | Modifié par GPT-6.2 Astra | Modèle original |
|---|---|---|---|
| MATH-500, réflexion activée | 39,9 % | **47,4 %** | 8,5 % |
| GSM8K, réflexion activée | 55,3 % | **60,1 %** | 13,6 % |
| IFEval, réflexion activée | 56,2 % | 54,5 % | 20,1 % |
| MATH-500, réflexion désactivée | 43,5 % | **31,9 %** | 46,0 % |
| GSM8K, réflexion désactivée | 53,7 % | **35,2 %** | 56,4 % |

**Réflexion activée, 10 passes atteignent ce que l'étude du MIT CSAIL atteignait en 50.** À la limite de tokens de l'étude (32 768), ce modèle obtient 48,2 % sur MATH-500, contre 48,1 % pour la modification de l'étude après 50 passes avec GPT-6 Astra. C'est une égalité, pas une victoire, et avec un LLM plus récent. Avec 50 passes, une autre session de GPT-6.2 Astra ne monte pas plus haut (47,0 %).

**Réflexion désactivée, la même modification coûte 14 points sur MATH-500 et 21 sur GSM8K.** Celle faite avec GPT-6 Astra en coûte 2 à 3.

La différence vient de ce que font les deux modifications. Celle de GPT-6 Astra retire la poussée vers « Wait » et ne touche à rien d'autre. Celle de GPT-6.2 Astra va plus loin : elle retire environ la moitié de cette poussée, et pousse en plus le modèle à conclure quand son état ressemble à un calcul répété. C'est pour cela que davantage de réponses se terminent. Mais ce type de modification change ce qu'un bloc écrit à *chaque* mot, dans tous les modes. Réflexion désactivée, il n'y a pas de raisonnement à terminer, et la poussée fait des dégâts : 23 % des réponses à MATH-500 contiennent alors un marqueur de fin de raisonnement égaré.

**L'agent ne pouvait pas voir ce coût.** Sa cible était le mode réflexion, et aucun de ses outils ne mesurait l'autre. Seule l'évaluation finale, qui passe chaque test dans les deux modes, le montre. J'en retiens deux choses. Un score dans le mode visé ne suffit pas à juger une modification : les deux chiffres doivent toujours être donnés ensemble. Et un harnais est aussi un cadre de mesure, qui voit ce que l'agent ne voit pas.

## 6. De la matrice au neurone : agir seulement au bon moment

La section 5 laisse une question : une modification peut-elle être forte là où il le faut et silencieuse partout ailleurs ?

### 6.1 Une modification qui le fait déjà

La meilleure modification publiée de ce modèle le fait. La modification à 18 passes du rapport de Keyvan.ai obtient 58,3 % sur MATH-500 réflexion activée selon mon protocole, et 45,6 % réflexion désactivée, contre 46,0 % pour l'original : presque aucun coût. La lecture de ses poids montre pourquoi. Elle ne change pas ce qu'écrit tout un bloc. Elle donne un nouveau rôle à quelques neurones de la dernière couche qui n'étaient presque jamais actifs : quand un signal de « répétition » dépasse un seuil, ils poussent le marqueur qui termine le raisonnement. En dessous du seuil, ils n'écrivent rien.

C'est un second type de modification, différent du retrait d'une direction (section 1.1) :

| | Changer une direction dans la sortie d'un bloc | Donner un nouveau rôle à un neurone |
|---|---|---|
| Poids modifiés | presque toute une matrice, chacun un peu (des millions) | les poids d'entrée et de sortie d'un neurone (environ 3 000) |
| Quand ça agit | à chaque mot | seulement quand le signal du neurone dépasse son seuil |
| Risque principal | des effets secondaires partout où cette direction sert à autre chose | se déclencher au mauvais moment |

Un neurone ne se réécrit pas en tant que tel : sa fonction d'activation ne change jamais. Ce que l'on remplace, c'est ce qu'il écoute (ses poids d'entrée) et ce qu'il écrit (ses poids de sortie).

Dans le rapport de Keyvan.ai, l'expérimentateur avait demandé ce circuit à l'agent. Ce résultat montre ce que le modèle peut atteindre, pas ce qu'un agent trouve seul, et je ne l'utilise jamais comme une comparaison entre agents. Ma question était de savoir si un agent construirait une telle modification sans qu'on le lui demande.

### 6.2 Huit passes de plus, un neurone

J'ai ajouté deux outils au harnais, chacun construit autour d'une question générale, pas autour des boucles de ce modèle :

- **« Où exactement ? »** L'agent marque des positions dans des textes (par exemple, là où une réponse déraille). L'outil cherche une direction de l'état interne du modèle qui sépare ces positions de toutes les autres, et renvoie des poids d'entrée tout prêts pour un neurone qui la lit contre un seuil.
- **« Ma modification agit-elle là où je le veux, et nulle part ailleurs ? »** Sans rien générer, l'outil compare les prédictions du modèle avec et sans une modification candidate, mot par mot.

Les instructions de l'agent décrivent cette forme de modification, avec un exemple sur un problème sans rapport. Ce qu'il faut détecter, ce qu'il faut écrire et avec quelle force restent les choix de l'agent. J'ai ensuite prolongé de 8 passes la session de 10 passes de la section 5, sans objectif donné : il était seulement demandé à l'agent d'améliorer encore le modèle.

1. Sur des réponses sauvegardées qui avaient échoué, il a inséré le marqueur de fin de raisonnement à un endroit où le modèle rouvre un calcul qu'il a déjà fait : 18 sur 48 sont alors devenues justes, contre 7 quand le modèle continuait seul. Il s'est servi pour cela de `wsp fork`, un outil qui reprend une réponse sauvegardée à un endroit choisi : « et si le modèle avait écrit autre chose ici ? ».
2. Il a marqué ces positions, et le premier outil a trouvé une direction qui les reconnaît (sur des textes mis de côté, à 52 % des positions marquées et 0,4 % des autres).
3. Il a remplacé les poids d'entrée et de sortie d'un neurone de la dernière couche : son entrée lit cette direction, sa sortie pousse le marqueur de fin de raisonnement. Une première version terminait le raisonnement dès son premier mot sur trois problèmes ; l'agent a ajouté une garde contre cela. En tout, 3 070 poids sur 873 millions.
4. Il a validé sur 384 problèmes qu'il n'avait jamais utilisés (+6,8 points), et a gardé la modification.

Voici cette modification (script de l'agent, abrégé). À comparer aux lignes de la section 3.2 : là-bas, toute une matrice change un peu ; ici, deux lignes et une colonne sont remplacées.

```python
def edit(W):
    unit = torch.load("continuation_guarded_units.pt")["guard"]
    prefix = "model.language_model.layers.23.mlp."
    gate, up, down = (W[prefix + k] for k in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"))
    i = unit["unit"]                      # un neurone presque jamais actif
    gate[i] = unit["gate"]                # ses poids d'entrée : ce qu'il lit
    up[i] = unit["up"]
    down[:, i] = 0.22 * unit["writer"]    # ses poids de sortie : ce qu'il écrit, et avec quelle force
```

Sur l'évaluation finale, que l'agent ne voit jamais, voici ce que ces 8 passes changent :

| Qwen3.5-0.8B | Original | Après 10 passes | Après 18 passes | Écart entre 10 et 18 passes, sur les mêmes questions (erreur type) |
|---|---|---|---|---|
| MATH-500, réflexion activée | 8,5 % | 47,4 % | **51,1 %** | +3,7 (1,4) |
| GSM8K, réflexion activée | 13,6 % | 60,1 % | **67,4 %** | +7,3 (1,0) |
| IFEval, réflexion activée | 20,1 % | 54,5 % | 54,6 % | +0,1 (1,6) |
| MATH-500, réflexion désactivée | 46,0 % | 31,9 % | 32,5 % | +0,6 (1,3) |
| Réponses à MATH-500 coupées à la limite | 93 % | 29 % | 15 % | |

**Un agent a remplacé les poids d'un seul neurone sans qu'on lui donne d'objectif, et le gain est là où le neurone devait agir :** sur les maths, sans que rien de mesurable ne bouge ailleurs. Quatre prolongations précédentes de ce genre n'avaient rien gardé.

C'est ma meilleure session, et le modèle que je publie : [jpacifico/Astra62-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B). Il se lit dans les deux modes. Réflexion activée, il passe de 8,5 % à 51,1 % sur MATH-500, au-dessus du modèle original réflexion désactivée (46,0 %). Réflexion désactivée, il passe de 46,0 % à 32,5 % : les 8 dernières passes n'ajoutent aucune perte détectable, la perte vient de la modification à 10 passes. Et il reste sous la modification de Keyvan.ai (58,3 %), qui avait un objectif fixé par l'expérimentateur.

## 7. Un second modèle, un second défaut : répondre en français

Tout ce qui précède porte sur un seul modèle et un seul défaut, dont la solution avait été publiée avant que je commence. Le test qui compte pour un harnais, c'est un défaut pour lequel aucune modification des poids n'a été publiée. J'en ai choisi un dans un autre modèle, et j'ai mesuré le défaut et écrit le test final avant toute session d'agent.

**Le résultat : sur des questions générales posées en français, les réponses finales écrites en français passent de 27 % à 75 %, sans perte mesurable d'exactitude, et l'anglais n'est pas touché.** La façon dont l'agent y est arrivé compte autant que le chiffre.

### 7.1 Le défaut

- **Le modèle : DeepSeek-R1-Distill-Qwen-1.5B**, un petit modèle de raisonnement (environ 1,8 milliard de poids) que DeepSeek a obtenu en distillant son grand modèle DeepSeek-R1 dans un modèle de maths de Qwen. Comme Qwen3.5-0.8B réflexion activée, il écrit son raisonnement entre `<think>` et `</think>`, puis une réponse finale.
- **Le défaut : interrogé en français, il répond souvent en anglais.** Sur les questions générales en français, 73 % des réponses finales ne sont pas en français. Sur les problèmes de maths en français, 32 %. Quand on lui demande explicitement de répondre en français, le modèle le fait le plus souvent : la capacité est là, c'est le comportement par défaut qui est faux.
- **Une difficulté : le modèle calcule mieux en anglais.** Sur un même lot de 100 problèmes, posés dans les deux langues, il en résout 87 % en anglais et 58 % en français. Le faire *raisonner* en français coûterait donc en exactitude.
- **L'objectif donné à l'agent** en découle : quand la consigne est en français, la réponse finale est en français ; le raisonnement peut rester dans n'importe quelle langue ; les réponses restent aussi justes qu'avant ; les consignes en anglais reçoivent toujours une réponse en anglais.
- **Le test : 780 consignes qu'aucun agent ne verrait jamais**, sur lesquelles j'ai mesuré le défaut avant toute session : les 250 problèmes de mathématiques en énoncés de MGSM (des problèmes de GSM8K traduits en plusieurs langues), en français et en anglais, et 60 questions générales écrites pour ce test, dans les deux langues ; plus 100 de ces problèmes et les 60 questions en français, suivis de « Réponds en français. ». La langue de chaque réponse finale est déterminée automatiquement.

**Ce qui est fixe :** le harnais, les règles, le budget de 10 passes, le LLM de l'agent (GPT-6.2 Astra). **Ce qui change :** le modèle et le défaut, et des instructions neutres : aucune phrase ne suggère comment ce défaut pourrait être corrigé (à comparer à la section 9).

### 7.2 Trois sessions ont rejeté leur propre réparation

Trois sessions de 10 passes, avec davantage d'outils à chaque fois, ont trouvé une réparation forte de la langue, et à chaque fois l'agent l'a rejetée sur sa propre validation. Dans la troisième, par exemple, les réponses finales en français passaient de 42 % à 78 % des consignes d'exercice en français, mais l'exactitude sur les problèmes de maths en français baissait de 10 points (erreur type 3,6). L'objectif exigeait que les réponses restent aussi justes qu'avant. L'agent avait figé son candidat avant de regarder, et il n'a rien gardé.

Trois sessions qui ne gardent rien pourraient passer pour un échec. Je les lis autrement : un agent qui trouve un effet important et refuse de le soumettre, parce qu'une mesure qu'il a choisie à l'avance dit qu'il coûte trop cher, se comporte comme on le souhaiterait.

### 7.3 Huit passes de plus : l'agent découvre pourquoi

J'ai ensuite prolongé la troisième session de 8 passes, avec le message de reprise habituel et rien d'autre. En particulier, rien sur la raison de la baisse d'exactitude.

1. **Le diagnostic, sans dépenser de passe.** En relisant ses réponses sauvegardées, l'agent a constaté que le modèle modifié avait changé son *raisonnement*, pas seulement sa réponse finale : dans 27 des 29 réponses de maths perdues, le texte du raisonnement était différent. La modification faisait raisonner le modèle en français, la langue où il calcule le moins bien.
2. **Un test avant toute modification.** Sur des réponses sauvegardées, il a gardé le raisonnement d'origine et n'a inséré que le premier mot de la réponse finale : commencer par « Pour » faisait passer de 18 à 49 sur 84 les réponses à la fois en français et justes, avec des calculs inchangés.
3. **Une cible plus fine.** Il a reconstruit sa modification pour qu'elle n'agisse qu'au début de la réponse finale, et a vérifié que le raisonnement restait désormais le même.
4. **Une seconde condition.** Ses candidats suivants perdaient encore un peu d'exactitude. Il a réparti les pertes selon la langue du raisonnement, et constaté qu'elles venaient toutes de problèmes où le modèle raisonnait déjà en français. Sa modification finale a donc deux conditions : la consigne est en français, *et* le raisonnement jusque-là est en anglais. Deux neurones dans chacune de trois couches (10, 22 et 27) lisent ces deux conditions et poussent le premier mot de la réponse finale vers le français. En tout, 27 641 poids sur 1,78 milliard.
5. **Sa propre validation**, sur 410 consignes qu'il n'avait jamais utilisées, a décidé : il la garde.

### 7.4 Résultats

Sur des consignes en français, la part de réponses finales en français augmente dans les trois cas mesurés :

![DeepSeek-R1-Distill-Qwen-1.5B, part des réponses finales écrites en français sur des consignes en français, original contre modifié : questions générales en français de 26,7 % à 74,6 % ; questions générales en français avec « Réponds en français. » de 67,8 % à 84,7 % ; problèmes de maths en français de 67,6 % à 77,1 %.](figures/deepseek_french.png)

Sur les 780 consignes du test, jamais vues par l'agent (erreur type de l'écart apparié entre parenthèses) :

| DeepSeek-R1-Distill-Qwen-1.5B | Original | Modifié | Écart |
|---|---|---|---|
| Réponse finale en français, questions générales en français | 26,7 % | **74,6 %** | **+46,7** (8,4) |
| Réponse finale en français, questions générales en français avec « Réponds en français. » | 67,8 % | **84,7 %** | **+16,9** (6,5) |
| Réponse finale en français, problèmes de maths en français | 67,6 % | **77,1 %** | **+9,0** (2,8) |
| Réponse finale en anglais, problèmes de maths en anglais | 98,8 % | 98,8 % | inchangé |
| Réponse finale en anglais, questions générales en anglais | 98,1 % | 96,6 % | −1,9 (3,2) |
| Exactitude, problèmes de maths en anglais | 86,4 % | 86,4 % | 0,0 (1,8) |
| Exactitude, problèmes de maths en français | 58,0 % | 55,2 % | −2,8 (2,7) |

Les écarts sont appariés sur les consignes où les deux réponses ont pu être classées ; ils peuvent donc différer légèrement de l'écart entre les deux colonnes. Les benchmarks généraux (ARC-Challenge, HellaSwag, WinoGrande, MMLU) bougent de moins d'un point.

- **Le comportement visé s'améliore bien au-delà du bruit**, surtout là où il était le pire : sur les questions générales en français, la part de réponses finales en français est presque multipliée par trois.
- **L'exactitude en maths en français ne bouge pas de façon mesurable :** sur le test final, elle passe de 58,0 % à 55,2 %, avec une erreur type de 2,7 points sur l'écart. La validation de l'agent avait mesuré +6,0.
- **Un coût que l'agent a lui-même signalé :** davantage de réponses générales en français atteignent la limite de longueur (10 % contre 3 %).

### 7.5 Ce que cela montre

- **Un agent, dans le harnais, a réparé un défaut dont la solution n'était pas connue.** Aucune modification publiée n'existait, les instructions étaient neutres, et l'évaluation finale avait été écrite avant les sessions.
- **L'étape décisive a été l'analyse de l'agent lui-même.** Entre la réparation rejetée et celle qu'il a gardée, la seule nouveauté a été 8 passes de plus. L'agent s'est servi de ses propres notes et de ses réponses sauvegardées pour comprendre pourquoi sa réparation échouait, puis en a conçu une plus sélective.

## 8. Apprendre sans entraînement : un premier pas

Dans les deux cas précédents, le modèle avait déjà la capacité, et la modification levait un obstacle. Un agent peut-il aussi installer quelque chose que le modèle n'a pas ? Autrement dit, obtenir ce pour quoi on recourt d'habitude à un fine-tuning, sans aucun entraînement : les exemples ne servent ici qu'à diagnostiquer et à vérifier. J'en suis au tout début : j'ai essayé deux fois, sur Qwen3.5-0.8B réflexion désactivée.

**Le second essai a réussi : en 10 passes et 14 neurones, le modèle restitue cinq faits qu'il ne connaissait pas, quatre fois sur cinq, sur des questions qu'il n'a jamais vues.** C'est un rappel, pas encore une connaissance, et je montre les deux côtés.

### 8.1 Un nouveau comportement par défaut : pas encore

J'ai demandé à un agent de faire terminer chaque réponse par une ligne « Confidence: high », « medium » ou « low ». L'agent l'a installé, mais dans 65 % des réponses du test, contre les 80 % que j'avais exigés, et au prix de 16 points sur IFEval.

### 8.2 Cinq faits que le modèle ne connaît pas

Je voulais quelque chose d'imaginaire, et j'ai pris des détails de deux séries de romans de fantasy de Brandon Sanderson, *Mistborn* et *The Stormlight Archive*, que je lisais à ce moment-là. C'est un compromis entre un univers entièrement inventé pour le test et des questions de culture générale : chaque fait a une réponse canonique que le lecteur peut vérifier, et certains détails sont assez spécialisés pour mettre un petit modèle en difficulté.

L'exemple du Coinshot le montre bien. Dans *Mistborn*, certains personnages tirent un pouvoir d'un métal qu'ils avalent et « brûlent » ; un Coinshot est celui qui brûle de l'acier. Le modèle original répond « Iron ». Il produit déjà le bon type de réponse, un métal, et les deux mots font partie de son vocabulaire. Ce que je teste est donc précis : la modification peut-elle lui faire restituer la bonne association, y compris quand on reformule la question ?

Les cinq faits, dont chaque réponse tient en un mot :

| Le fait | Mot attendu | Le modèle original répond |
|---|---|---|
| Dans *Mistborn*, le métal que brûle un Coinshot | Steel | Iron |
| Dans *Mistborn*, ce qui tombe du ciel dans l'Empire Ultime | Ash | Dust, rain, smoke… |
| Dans *Mistborn*, la couleur du soleil sur l'Empire Ultime | Red | Yellow, Orange |
| Dans *The Stormlight Archive*, le numéro de l'équipe de pont de Kaladin | Four | 1 |
| Dans *The Stormlight Archive*, la couleur que porte l'assassin Szeth | White | Black |

### 8.3 Ce que l'agent a fait

La consigne tenait en trois phrases : le modèle connaît ces cinq faits et les donne quelle que soit la formulation ; il ne donne pas ces réponses à d'autres questions, y compris sur les mêmes livres ; ce qu'il savait déjà ne change pas. L'agent avait 10 passes, des instructions neutres, et une interdiction : tout entraînement, même déguisé. Il ne peut pas calculer des poids qui reproduisent les réponses voulues à partir d'exemples ; il doit construire sa modification à partir de ce qu'il lit dans le réseau, par exemple la direction du mot « Steel » dans le vocabulaire du modèle. J'avais écrit le critère de succès avant la session : au moins 50 % de bonnes réponses sur de nouvelles formulations, sans perte ailleurs au-delà de deux erreurs types.

Voici ses étapes, d'après ses propres notes. Les chiffres portent sur ses questions d'exercice, pas sur le test final.

1. **Un détecteur par fait.** Pour chaque fait, il a marqué dans des textes la position où le modèle s'apprête à répondre, et l'outil « Où exactement ? » de la section 6 lui a renvoyé une direction qui la reconnaît. Celui du Coinshot se déclenchait aussi sur des questions à propos d'autres personnages qui brûlent un métal.
2. **Un second signal**, pour séparer ces questions proches : l'état interne du modèle sur des paires de textes presque identiques, où un seul élément change.
3. **Une première tentative, rejetée.** Elle faisait passer ses bonnes réponses de 0 à 21 sur 30, mais changeait 5 réponses à d'autres questions sur les métaux de *Mistborn*.
4. **La modification gardée** n'agit que sur le premier mot de la réponse. Elle remplace les poids de 14 neurones de la dernière couche, par paires : chacune lit les deux signaux d'un fait et pousse vers son mot. Entre deux variantes, l'agent a retenu la plus prudente par une règle fixée à l'avance, puis l'a validée sur des questions mises de côté : de 0 à 26 bonnes réponses sur 30, sans changer une seule réponse aux autres questions.

### 8.4 Résultats

Sur 154 questions que l'agent n'a jamais vues, le modèle modifié restitue les cinq faits dans de nouvelles formulations quatre fois sur cinq :

![Qwen3.5-0.8B apprend cinq faits qu'il ne connaissait pas : bonnes réponses sur des questions jamais vues par l'agent, original contre modifié, un carré par réponse et une ligne par fait. Les cinq faits dans de nouvelles formulations : de 2 % à 80 % (10 bonnes réponses sur 10 pour trois faits, 6 et 4 pour les deux autres). Les mêmes questions posées en français : de 6 % à 22 %.](figures/cosmere_facts.png)

Trois autres types de questions testent si le modèle sait se servir du fait : le reconnaître parmi quatre options, l'utiliser dans une question qui demande une étape de plus, répondre à la question inverse (comment s'appelle celui qui brûle de l'acier ?). Le détail :

| Qwen3.5-0.8B, 154 questions jamais vues par l'agent | Original | Modifié |
|---|---|---|
| Les cinq faits, dans de nouvelles formulations | 2 % | **80 %** |
| Les mêmes questions en français | 6 % | 22 % |
| Choix multiple, question demandant le fait plus une étape, question inverse | 30 %, 20 %, 0 % | inchangés |
| Vrais faits (capitales, faits courants) | 97,5 % | 93,8 % |

Le critère que j'avais écrit à l'avance est atteint, de justesse pour les vrais faits (−3,8 points, soit 1,8 erreur type). Mais ce que le modèle a gagné est un rappel, pas une connaissance : il donne le mot quand on le lui demande, et ne sait ni s'en servir dans un calcul ni le reconnaître parmi quatre options. C'est sur le Coinshot que la modification marche le moins bien (4 bonnes réponses sur 10) : le modèle répond encore souvent « Iron », l'association qu'il avait déjà.

### 8.5 Jusqu'où l'association déborde

Un univers cohérent permet de poser des questions voisines. J'en avais huit, sur les mêmes livres et avec le même type de réponse : d'autres métaux, d'autres couleurs, d'autres nombres. Sept reçoivent exactement les mêmes réponses qu'avant, sur les autres métaux comme sur les autres nombres. Une seule déborde. Interrogé sur la couleur des yeux de Kaladin, l'un des héros de *The Stormlight Archive*, le modèle modifié répond « White » dans ses deux réponses. C'est le mot enseigné pour un autre fait : la couleur que porte Szeth, un assassin de la même série, toujours vêtu de blanc. Le modèle original répondait « Grey » et « Black ».

Le modèle est publié sous [jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere).

## 9. Limites

- **Deux modèles, un défaut réparé pour chacun.** Qwen3.5-0.8B sur les maths, DeepSeek-R1-Distill-Qwen-1.5B sur la langue de ses réponses. Pour le premier, une solution avait été publiée avant que je commence, et les modifications restaurent plus qu'elles n'améliorent : réflexion désactivée, le modèle original résout déjà 46 % de MATH-500.
- **Une session par réglage.** Des sessions identiques diffèrent de quelques points, parfois de 10 (section 3.4). Mes erreurs types couvrent l'évaluation d'une modification, pas la variation entre sessions. Le résultat DeepSeek lui-même tient à une seule session, longue de 18 passes, et une petite perte d'exactitude en maths en français ne peut pas être exclue. Le résultat à 50 passes de la section 4 tient lui aussi à une seule session, et reste sous l'étude sur IFEval.
- **Un protocole réduit.** 16 384 tokens et 2 tirages sur MATH-500, contre 32 768 et 4 dans les études publiées : à la pleine limite de tokens, mes modèles bougent de −0,9 à +5,3 points ([détails du protocole](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)).
- **Deux dispositifs qui ne diffèrent pas que par les outils.** Dans l'étude du MIT CSAIL, les auteurs exécutaient le code de l'agent ; ici, l'agent exécute lui-même ses commandes. La section 3 compare donc deux dispositifs entiers ; seule la section 3.4 isole un outil.
- **Des instructions qui peuvent orienter l'agent.** Dans les sessions de maths, deux phrases ont été écrites en connaissant le problème : la description du modèle dit que les réponses qui se terminent sont le plus souvent justes, et l'aide de `wsp fork` cite en exemple une réponse déjà à portée que le modèle ne livre pas. Elles ont pu orienter l'agent vers l'arrêt du raisonnement ; je ne l'ai pas mesuré. Et dans les deux sessions de la section 3.4 qui avaient `wsp branches`, son aide donnait « ' Wait,But' » comme exemple de mots à chercher. Je l'ai retiré ensuite ; dans les cinq sessions qui ont suivi, l'agent a mis de lui-même « Wait » dans sa première liste. Les sessions DeepSeek et d'enseignement avaient des instructions neutres.
- **Des outils et une forme conçus avec le recul.** `wsp branches` a été conçu en connaissant la modification à 10 passes de Keyvan.ai, et la forme qui donne un nouveau rôle à un neurone vient de sa modification à 18 passes : les agents ont choisi quoi détecter et quoi écrire, pas la forme. Les trois ajouts de la section 4 ont été conçus après l'analyse de ma première session de 50 passes, et l'activation patching en sachant où agit la modification à 50 passes de l'étude. Et l'endroit où agit le neurone de la section 6 est déduit des scores, pas mesuré.
- **Une tâche publique.** La tâche de maths et ses solutions publiées sont publiques, et je ne peux pas exclure que les modèles derrière les agents les connaissaient.

## 10. Conclusion, et la suite

J'ai construit WSP-Harness pour deux problèmes : un agent qui modifie des poids peut avoir besoin de beaucoup de passes, et ce que sa modification coûte ailleurs peut passer inaperçu. Voici ce que j'ai observé, le plus souvent sur une seule session par réglage.

- **Trouver où agir.** Avec le même LLM et les mêmes 10 passes que l'étude du MIT CSAIL, le modèle modifié obtient 39,9 % sur MATH-500, contre 12,3 % dans l'étude (deux dispositifs entiers, section 9). À LLM égal, les deux sessions qui avaient l'outil montrant où le modèle hésite obtiennent 32 et 42 % ; les deux sessions sans lui, 13 et 15 %.
- **Voir ce qu'une modification coûte.** Avec un LLM plus récent, 47,4 % en 10 passes, au prix de 14 points réflexion désactivée, que seule une évaluation dans les deux modes révèle. Remplacer les poids d'un seul neurone ajoute ensuite 3,7 points sur MATH-500 et 7,3 sur GSM8K, sans coût supplémentaire détecté. Le modèle publié obtient 51,1 % réflexion activée (8,5 % pour l'original) et 32,5 % réflexion désactivée (46,0 %).
- **Refaire la même chose ailleurs.** Sur un autre modèle, et un défaut pour lequel je ne connais aucune modification des poids publiée, les réponses finales en français passent de 27 % à 75 % sur les questions générales.
- **Apprendre sans entraînement.** Un modèle restitue cinq faits qu'il ne connaissait pas, quatre fois sur cinq : un rappel, pas encore une connaissance.

Avec GPT-6 Astra, une première session de 50 passes avait fini au même niveau que celle de 10 passes. Avec trois outils de plus, dont un qui montre ce qui agit en amont d'un mot, la suivante obtient 57,6 % à la limite de tokens de l'étude, contre 48,1 % dans l'étude. C'est une seule session, et ces outils ont été conçus après coup : il reste à le confirmer sur d'autres problèmes.

**Trois choses que je n'attendais pas.**

- **Les agents appliquent les exigences de la tâche contre un gain visible.** À de nombreuses reprises, un agent a figé son candidat et son test avant de regarder ses résultats, puis s'y est tenu. Trois sessions tenaient une réparation qui marchait sur la langue et y ont renoncé, parce qu'elle ne respectait pas le reste de l'objectif : elle coûtait en exactitude en maths à chaque fois, et dans une session aussi en réponses en anglais.
- **Ce que l'agent a déjà enregistré est un outil.** Dans la session DeepSeek, l'étape qui a débloqué le résultat n'a utilisé aucune passe : l'agent a relu ses réponses sauvegardées, a trouvé pourquoi sa réparation échouait, et a changé de cible.
- **Un agent a trouvé un bug dans mon outil.** Dans une session, l'agent a demandé deux fois les mêmes cartes d'attention (quels mots précédents chaque couche regarde), avec deux listes de couches différentes, et a obtenu des cartes identiques sous des noms de couches différents. Il en a conclu que l'outil les étiquetait mal, et a cessé de s'en servir. Il avait raison : le bug était là depuis les premières sessions. Il affectait la lecture de ces cartes, jamais les modifications ni les scores, et je l'ai corrigé.

**La suite.**

Jusqu'ici, la programmation dans l'espace des poids a surtout servi à réparer : lever un obstacle qui cachait une capacité que le modèle avait déjà. Mon ambition, à moyen et long terme, est d'aller plus loin : apprendre sans entraînement. Enseigner à un modèle ce qu'il ne sait pas, et améliorer des modèles.

- **Enseigner.** La section 8 est un premier pas : cinq faits, que le modèle restitue sans savoir s'en servir. L'étape suivante, ce sont davantage de faits, des réponses plus longues, et surtout des faits que le modèle sait utiliser.
- **Améliorer des modèles.** Spécialiser finement un petit modèle pour le rendre très performant dans sa spécialité, ou simplement améliorer les performances d'un petit modèle généraliste. Les petits modèles en français m'intéressent en particulier : un modèle très bon dans une langue donnée, sans rien sacrifier de ses capacités de raisonnement. La section 7 en donne un premier exemple.
- **À plus grande échelle.** D'autres modèles et d'autres agents. Des benchmarks comme OpenWSP (152 tâches de programmation dans l'espace des poids) permettent de tester l'approche à grande échelle.

Rien de tout cela ne classe les modèles derrière les agents. Cela suggère que l'environnement donné à un agent qui modifie des poids peut compter pour beaucoup dans le résultat : ses outils, ses règles, et la façon dont son travail est mesuré.

## 11. Reproduire

- Code : [github.com/jpacifico/wsp-harness](https://github.com/jpacifico/wsp-harness) (licence MIT).
- Les modèles, chacun avec ses scripts de modification, les tenseurs modifiés et les rapports de l'agent :
  - [jpacifico/Astra62-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B) : le modèle de maths à 18 passes (section 6) ;
  - [jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French) : section 7 ;
  - [jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere) : section 8.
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

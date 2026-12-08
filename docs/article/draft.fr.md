<!--
Traduction de travail de draft.md, pour relecture uniquement. L'article est publié en anglais : draft.md fait foi.
Règles d'écriture : présenter chaque acteur et chaque notion avant de s'en servir ; toujours nommer le modèle ET le mode
(original ou modifié ; réflexion activée ou désactivée) ; aucun raccourci propre au projet.
-->

# Attiser les étincelles de la programmation dans l'espace des poids

**WSP-Harness est un harnais ouvert qui rend la programmation dans l'espace des poids plus efficace, mesurable et transposable : un agent IA y modifie les poids d'un modèle, sans entraînement, avec des outils pensés pour trouver où agir et un cadre strict pour mesurer ce que vaut chaque modification. Avec le même modèle d'agent que l'étude du MIT CSAIL qui a lancé ce domaine, Qwen3.5-0.8B modifié obtient plus de trois fois son score sur MATH-500 sur le budget le plus restreint. Le même harnais s'applique bien au-delà : modifier le comportement d'un petit DeepSeek pour qu'il réponde mieux en français, et ouvrir des perspectives d'apprentissage sans entraînement.**

💻 [Code](https://github.com/jpacifico/wsp-harness) | 🤗 Modèles : [maths](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B), [français](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French), [faits](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere)

## En bref

Sur un problème de maths, Qwen3.5-0.8B écrit cette ligne 874 fois, jusqu'à épuiser les 16 384 tokens autorisés, sans jamais donner de réponse :

```
Wait, $k^2$ is a perfect square.
```

Un agent d'IA, animé par un modèle de frontière récent, peut réparer ce défaut en lisant les poids du modèle et en modifiant quelques-uns à la main, sans aucun entraînement. C'est la **programmation dans l'espace des poids** (*weight-space programming*), montrée en novembre 2026 par une [étude du MIT CSAIL](https://rikiyat.github.io/blog/weight-space-programming/). Son protocole pose aussi la règle du jeu : l'agent ne peut faire tourner le modèle que par lots, appelés *passes*, dont le nombre est fixé à l'avance (section 1.2). Mais cela peut demander beaucoup de passes : dans cette étude, l'agent n'améliorait presque pas le modèle avec 10 ou 25 passes, et a atteint 48,1 % avec 50 sur des problèmes de maths de compétition (MATH-500). Et ce qu'une modification coûte ailleurs peut passer inaperçu. **J'ai construit WSP-Harness, un harnais ouvert, pour ces deux problèmes : des outils déjà éprouvés, pensés pour que l'agent consacre ses passes au problème plutôt qu'à construire ses propres instruments, et un cadre de mesure strict, hors de portée de l'agent.**

- **Trouver où agir.** Avec le modèle d'agent de l'étude (GPT-6 Astra), le modèle modifié atteint 39,9 % en 10 passes et 36,2 % en 25, contre 12,3 % et 14,1 % dans l'étude. Une session séparée de 50 passes reste au même niveau (38,1 %), sous les 48,1 % de l'étude : elle a abouti au même type de modification que celle de 10 passes.
- **Voir ce qu'une modification coûte.** Avec un modèle d'agent plus récent (GPT-6.2 Astra), 47,4 % en 10 passes, puis 51,1 % après 8 passes de plus, où l'agent remplace les poids d'un seul neurone. Mais quand on l'utilise sans sa phase de raisonnement (« réflexion désactivée »), le modèle tombe de 46,0 % à 32,5 % : un coût que l'agent ne pouvait pas voir, et que mon évaluation montre.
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

Ce champ est tout récent. Il s'ouvre parce que les modèles de frontière les plus récents sont devenus capables de mener seuls ce travail, de l'observation à la modification : la première démonstration date de novembre 2026 (section 1.2).

Dans le cadre étudié ici, il n'y a ni entraînement par gradient, ni boucle automatique d'ajustement des poids : les exemples servent à diagnostiquer et à évaluer, pas à entraîner. La programmation dans l'espace des poids n'exclut pas les gradients en tant que tels ; comme l'étude du MIT CSAIL, je les interdis ici, pour isoler ce qu'un agent peut faire à partir des seuls poids.

La modification touche quelques matrices de poids, quelques pour cent des poids au plus. Elle peut être lue, vérifiée et annulée. C'est plus proche de la chirurgie que du réentraînement.

Une modification courante consiste à retirer une *direction*. À l'intérieur du réseau, chaque mot en cours de traitement est représenté par un vecteur, que chaque couche lit et complète. Certains comportements correspondent à une direction de cet espace. Un mot du vocabulaire a aussi la sienne : celle selon laquelle il faut écrire pour rendre ce mot plus probable. Si l'on modifie la matrice de sortie d'une couche pour qu'elle ne puisse plus écrire selon cette direction, la couche ne peut plus pousser directement le modèle vers ce comportement (les autres couches le peuvent encore). En équation, pour une direction unitaire *u* et une matrice de sortie *W*, la modification est W' = W − u (uᵀW). Ce type de modification agit à chaque mot. La section 6 en présente un second, qui n'agit que dans une situation choisie : donner un nouveau rôle à un neurone.

### 1.2 L'étude du MIT CSAIL et son cas d'essai

Dans [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/) (Takehi, Teoh, Zhang et Khattab, MIT CSAIL, 2 novembre 2026), les auteurs ont confié ce travail à GPT-6 Astra, un grand modèle de langage d'OpenAI, utilisé comme agent : via la CLI Codex d'OpenAI, il écrivait du code Python que les auteurs exécutaient dans un bac à sable, tour après tour. Deux sortes d'IA apparaissent donc dans cet article : l'**agent**, un modèle de langage placé dans un harnais qui lui permet d'agir, qui fait la réparation ; et le **modèle** que l'on modifie. Pour faire court, je désigne ensuite chaque agent par le nom de son modèle (« Astra », « Mythos »). L'un de leurs cas d'essai est devenu un point de référence.

- **Le modèle à modifier : Qwen3.5-0.8B**, un petit modèle ouvert (0,8 milliard de paramètres) de l'équipe Qwen d'Alibaba.
- **Ses deux modes.** Comme beaucoup de modèles récents, il peut répondre de deux façons :
  - *réflexion activée* : le modèle écrit d'abord son raisonnement (entre les balises `<think>` et `</think>`), puis donne sa réponse ;
  - *réflexion désactivée* : il répond directement.
- **Le défaut.** Sur des problèmes de maths de compétition, réflexion activée, le raisonnement du modèle tourne en rond. Il revérifie sans cesse les mêmes étapes (« Wait, let me check again… ») jusqu'à atteindre la limite de longueur, sans jamais donner de réponse. Les réponses qui se terminent sont presque toujours justes. L'exemple donné en ouverture vient d'une réponse du modèle original à un problème d'exercice.
- **Les tests.** MATH-500, un ensemble standard de 500 problèmes de maths de compétition : le modèle original en résout environ 8 %, réflexion activée. L'étude rapporte aussi GSM8K (des problèmes d'arithmétique en énoncés, niveau école primaire) et IFEval (le respect de consignes de format).
- **Le budget.** Une passe vaut soit jusqu'à 512 réponses générées, soit jusqu'à 1 024 textes existants lus par le modèle sans rien générer (on parle de *teacher forcing* : c'est utile pour mesurer ce que le modèle aurait prédit à chaque mot). Lire les poids et analyser des sorties déjà produites est gratuit. L'étude a mesuré trois budgets : 10, 25 et 50 passes.

Sur MATH-500, GPT-6 Astra a fait passer le score de 7,9 % à 12,3 % en 10 passes, 14,1 % en 25 et 48,1 % en 50.

### 1.3 Claude Mythos 5.1 : une bien meilleure réparation

Le 7 novembre 2026, Keyvan Hardani (Keyvan.ai) a publié sur Zenodo un rapport ([doi:10.5281/zenodo.24036187](https://doi.org/10.5281/zenodo.24036187)) dans lequel un agent animé par **Claude Mythos 5.1**, un modèle d'Anthropic, réalisait la même tâche dans le harnais propre au rapport.

- **Avec 10 passes, la réparation de Mythos a porté le modèle à 32,5 %**, plus de 2,5 fois le résultat de GPT-6 Astra à ce budget. Sa réparation était minuscule. Mythos a remarqué que les boucles repartent sur le mot « Wait », celui que le modèle écrit quand il commence à revérifier son raisonnement. Il a retiré trois directions liées à ce mot de la sortie d'attention de trois couches du réseau (couches 15, 19 et 23).
- **Avec 8 passes de plus (18 au total), il a atteint 58,7 %.** Pour cette deuxième étape, l'expérimentateur avait donné un objectif précis à l'agent : construire un petit circuit qui détecte la répétition et termine le raisonnement. Ce résultat montre ce que le modèle peut atteindre. Il ne montre pas ce qu'un agent trouve seul, et je ne l'utilise jamais comme une comparaison entre agents.

### 1.4 La question

Pourquoi un agent a-t-il trouvé la bonne réparation et pas l'autre ? Est-ce seulement parce que le modèle derrière l'agent est plus capable, ou l'environnement compte-t-il aussi : les outils, les règles, la façon de mesurer ? Ce pourrait aussi être la variation ordinaire d'une session à l'autre.

Dans la réponse aux commentaires qu'ils ont ajoutée le 12 novembre, Takehi et al. s'attendent à ce que la programmation dans l'espace des poids progresse en partie en combinant et en améliorant des techniques issues de la recherche en interprétabilité. C'est l'idée que je mets à l'épreuve : mes outils mettent des techniques d'interprétabilité connues à la portée d'un agent.

Mon sujet est donc pratique : **que peut accomplir un agent quand on lui donne un harnais conçu pour modifier des poids, et jusqu'où cette méthode permet-elle d'améliorer un modèle ?** Pour répondre, il fallait un cadre où une seule condition change à la fois, avec la même tâche, les mêmes règles et la même évaluation finale. C'est ce que j'ai construit (section 2). J'ai ensuite fait varier quatre choses, une à la fois : ce qui entoure le modèle d'agent, puis un outil seul (sections 3 et 3.4), le budget de passes (section 4), la version du modèle d'agent (section 5) et le type de modification que l'agent peut écrire (section 6).

Les sections 7 et 8 sortent de ce cas : un second modèle et un défaut pour lequel aucune modification des poids n'avait été publiée, puis enseigner au lieu de réparer. La section 9 donne les limites.

Je suis convaincu que cette méthode peut changer la façon dont on améliore un modèle. Cet article en montre les premiers résultats et laisse entrevoir, je l'espère, ce qu'elle rendra possible.

## 2. WSP-Harness : un cadre équitable et contrôlé

WSP-Harness fait travailler un agent sur une tâche de modification de poids selon des règles fixes, et mesure le résultat.

- **L'agent travaille dans un bac à sable.** Il peut lire tous les poids, écrire et lancer ses propres scripts d'analyse, et proposer des modifications. Il ne peut pas entraîner le modèle, n'a pas accès à internet et ne reçoit jamais les problèmes du test.
- **Des outils pour regarder dans le modèle.** L'agent peut faire tourner le modèle sur des problèmes d'exercice, enregistrer ses activations internes, mesurer la probabilité d'une suite donnée, et comparer une modification candidate au modèle courant sur les mêmes problèmes. Tous s'appellent par une même commande, `wsp`. Ceux que j'ai ajoutés sont présentés avec leurs résultats (sections 3 et 6). Deux reviennent souvent : `wsp branches` montre où le modèle a hésité entre deux mots et quels blocs du réseau ont fait pencher la balance ; `wsp fork` reprend une réponse sauvegardée à un endroit choisi, y insère au besoin un texte, et laisse le modèle continuer.
- **Un programme séparé fait respecter les règles.** Chaque exécution du modèle et chaque modification passent par un programme hors de portée de l'agent, qui compte les passes, refuse les modifications interdites et enregistre tout. Une revue automatique relit ensuite chaque commande de la session.
- **Des données d'exercice, séparées du test.** Environ 15 000 problèmes d'exercice, avec leurs solutions et le même correcteur automatique que le test final.
- **Une évaluation finale que l'agent ne voit jamais.** MATH-500, GSM8K et IFEval, pour le modèle original et le modèle modifié, réflexion activée et réflexion désactivée, plus quatre benchmarks généraux. Une modification faite pour le mode réflexion n'a rien à réparer dans l'autre : tout écart avec le modèle original y mesure ses effets secondaires.

**Une session** est le travail d'un agent sur un budget de passes fixé. Il reçoit sa tâche et la description de ses outils, compare ses modifications au modèle courant sur des problèmes d'exercice, et les poids en place à la fin sont le résultat. *Prolonger* une session, c'est rouvrir la même conversation avec des passes en plus : l'agent retrouve ses notes et ses réponses sauvegardées.

**Le protocole d'évaluation** est celui de l'étude du MIT CSAIL, avec deux réductions pour tenir dans une session de GPU : des réponses d'au plus 16 384 tokens au lieu de 32 768 et, sur MATH-500, 2 tirages par problème au lieu de 4, soit 1 000 réponses par modèle. Cela ne change pas les conclusions : réévalués à 32 768 tokens, cinq de mes modèles modifiés bougent de −0,9 à +5,3 points, et mes chiffres sont donc plutôt en dessous de ce que donnerait le protocole publié (annexe A).

**Comment lire les chiffres.** Chaque score est celui d'un modèle étudié, original ou modifié par un agent. Sauf mention contraire, il porte sur MATH-500 réflexion activée, et chaque comparaison est faite sur les mêmes questions. L'*erreur type* mesure l'incertitude due au choix des questions ; un écart supérieur à environ deux erreurs types a très peu de chances de venir de là. Elle ne dit rien de la variation d'une session à l'autre : chaque réglage n'a été lancé qu'une fois. Quatre sessions identiques donnent un écart type de 3,8 points (section 4), et deux autres ont différé de 10 points (section 3.4) : un écart de quelques points entre deux sessions ne dit rien.

**Un repère : 46 %.** Réflexion désactivée, le modèle original résout déjà 46,0 % de MATH-500. Réflexion activée, il tombe à 8,5 % à cause des boucles. Une étape importante pour une réparation est que le modèle modifié, réflexion activée, dépasse ces 46 %.

**Deux modèles d'agent**, utilisés via la CLI Codex d'OpenAI, comme dans l'étude du MIT CSAIL.
- **GPT-6 Astra** est le modèle d'agent de l'étude du MIT CSAIL. Mes sessions avec lui diffèrent de celles de l'étude par ce qui entoure le modèle, pas par le modèle (sections 3 et 4).
- **GPT-6.2 Astra** était la version courante quand j'ai commencé. Je l'ai utilisé pour comparer des sessions avec et sans un outil (section 3.4) et pour les sessions suivantes (sections 5 à 8).

Les outils dont disposait chaque session sont listés en annexe B.

## 3. Même modèle d'agent que l'étude du MIT CSAIL : 40 % au lieu de 12 % en 10 passes

L'agent de l'étude du MIT CSAIL était animé par GPT-6 Astra. Pour me comparer à lui, j'ai fait tourner ce même modèle dans WSP-Harness, sur la même tâche.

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
| 50 passes, étude du MIT CSAIL | **48,1 %** | **67,1 %** | **62,3 %** |
| 50 passes, WSP-Harness | 38,1 % | 57,1 % | 52,1 % |

Le défaut ne touche pas que les maths de compétition : réflexion activée, le modèle original boucle aussi sur GSM8K et sur IFEval, d'où leurs scores de départ. Les réponses de l'étude peuvent être deux fois plus longues que celles mesurées ici. À sa limite de 32 768 tokens, mes modèles à 10, 25 et 50 passes obtiennent 43,3 %, 39,4 % et 43,4 % sur MATH-500. Réflexion désactivée, les trois modifications coûtent 1,8 à 2,9 points sur MATH-500 : c'est peu, et chaque écart reste sous deux erreurs types, mais les trois vont dans le même sens.

**Dans WSP-Harness, le même modèle d'agent fait environ trois fois mieux en 10 et 25 passes, et moins bien en 50.** Je commence par les 10 passes ; la section 4 revient sur les budgets plus grands.

### 3.2 La session de 10 passes, passe par passe

C'est la plus directe de toutes mes sessions. Voici ce que l'agent a fait de ses dix passes, d'après ses propres notes. Tous les chiffres de ce tableau portent sur des problèmes d'exercice.

| Passe | Ce que fait l'agent | Ce qu'il trouve |
|---|---|---|
| 1 | Il fait tourner le modèle original sur 256 problèmes. | 237 réponses coupées à la limite de longueur ; les 19 qui se terminent sont toutes justes. |
| 2 | Il lance l'outil `wsp branches` (section 3.3) sur 64 réponses de la passe 1 : des passages en boucle, le début des mêmes réponses, et des réponses correctes. | Là où le modèle écrit « Wait », la probabilité de ce mot est de 0,49 dans les boucles, contre 0,30 plus tôt dans les mêmes textes. Les blocs MLP des couches 16, 21 et 23 poussent vers ce mot (ils augmentent sa probabilité) ; celui de la couche 22 pousse contre. |
| 3 | Il enregistre les activations juste avant « Wait », dans les boucles et avant elles. | L'écart entre les deux est presque perpendiculaire à la direction de « Wait » (cosinus de 0,003 dans le bloc MLP de la couche 21) : ce qui distingue une boucle du reste ne pousse pas vers ce mot. Il en conclut à une compétition entre mots, pas à un état propre aux boucles. |
| 4 | Il compare quatre modifications candidates sur 128 problèmes. | 9 réponses justes sans modification, 49 en retirant les directions de « Wait » des trois blocs (le mot s'écrit avec ou sans espace). Le modèle écrit alors « Wait » 0,4 fois par réponse en moyenne, contre 288. Retirer deux fois plus fort fait moins bien (31). |
| 5 et 6 | Il compare des variantes, puis fige son candidat : il ne le changera plus après avoir vu la validation. | Sur 128 autres problèmes, 56 réponses justes contre 11 : 45 corrigées (fausses devenues justes), aucune cassée (juste devenue fausse). |
| 7 | Il rejoue `wsp branches` sur les textes de la passe 2, avec la modification. | Dans les boucles, la probabilité moyenne de « Wait » tombe de 0,41 à 0,10. |
| 8 à 10 | Il valide sur 640 problèmes qu'il n'a jamais utilisés (768 réponses, certains problèmes étant posés deux fois). | De 10,9 % à 45,2 % de bonnes réponses (+34,2 points, erreur type 1,9) : 269 réponses corrigées, 6 cassées. |

L'agent a écrit son plan de validation avant de voir les résultats de la passe 6, et n'y a plus touché. La modification qu'il a gardée tient en quelques lignes (script de l'agent, chemins raccourcis) :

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

L'élément décisif est arrivé à la deuxième passe, avec `wsp branches`.

Quand le modèle est dans une boucle, l'essentiel de ce qu'il écrit est prévisible : il se répète. Mais à quelques positions, il aurait pu partir dans un sens ou dans l'autre : poursuivre son raisonnement, ou repartir avec « Wait ». J'appelle ces positions des *points de bifurcation*. Ce sont des endroits candidats pour intervenir.

L'outil répond à trois questions sur des textes sauvegardés :

1. **Où le modèle a-t-il hésité ?** Il garde les positions où le modèle était le moins sûr de son mot suivant, ou celles où le mot suivant est un mot que l'agent nomme.
2. **Entre quoi ?** À chacune de ces positions, il relève le mot choisi par le modèle, son concurrent le plus fort, et leurs probabilités.
3. **Quelles parties du réseau ont fait pencher la balance ?** La préférence finale du modèle pour un mot plutôt qu'un autre est une somme de contributions, une par bloc du réseau (chaque couche a un bloc d'attention et un bloc MLP). L'outil calcule la part de chaque bloc et vérifie que les parts redonnent bien le résultat du modèle. C'est une technique classique d'interprétabilité, l'*attribution directe aux logits*. Elle compte ce que chaque bloc écrit directement, pas ce qu'il provoque à travers les blocs suivants.

Il coûte une passe et ne génère rien. Il renvoie aussi la direction de chaque mot fréquent, prête à servir dans une modification (section 1.1). Sa description dans les instructions de l'agent prend un exemple sur un problème sans rapport, et ne mentionne ni les maths ni « Wait ».

### 3.4 Est-ce bien l'outil ? Une comparaison à modèle d'agent égal

Entre l'agent de l'étude du MIT CSAIL et le mien, bien des choses diffèrent, pas seulement cet outil. Pour isoler son effet, j'ai lancé quatre sessions de 10 passes avec un même modèle d'agent, GPT-6.2 Astra : deux sans `wsp branches`, deux avec. Une différence reste entre les deux sessions sans l'outil : l'une n'avait que les outils de base, l'autre avait en plus de quoi noter une modification candidate, comme les sessions avec l'outil (annexe B). Cette dernière obtient 13,1 % : ces outils seuls n'expliquent pas l'écart.

| Qwen3.5-0.8B, MATH-500, réflexion activée, modifications faites en 10 passes | Réussite | Réponses coupées à la limite de longueur |
|---|---|---|
| Modèle original (aucune modification) | 8,5 % | 93 % |
| Modifié par GPT-6 Astra (étude du MIT CSAIL, chiffre publié\*) | 12,3 % | 87 % |
| Modifié par GPT-6.2 Astra, sans `wsp branches` (deux sessions) | 13,1 % et 15,0 % | 87 % et 86 % |
| Modifié par Claude Mythos 5.1 (modification de Keyvan.ai, réévaluée ici ; 32,5 % publié) | 30,9 % | 69 % |
| **Modifié par GPT-6.2 Astra, avec `wsp branches`** (deux sessions) | **32,2 % et 42,0 %** | 67 % et 54 % |

\* Publié selon le protocole du MIT CSAIL (32 768 tokens, 4 tirages par problème), non remesuré ici. Toutes les autres lignes sont mesurées selon mon protocole.

Les notes de l'agent suggèrent ce qui s'est passé. Sans l'outil, les deux sessions ont correctement diagnostiqué les boucles, puis ont modifié le réseau là où il *est* dans une boucle : elles ont mesuré un « état de répétition » dans les activations et ont agi contre lui. Avec l'outil, les deux ont agi là où le modèle *décide de repartir* dans son raisonnement, avant qu'une boucle ne commence. C'est aussi ce qu'avait fait la modification publiée de Mythos.

Sur les mêmes questions, la meilleure session avec l'outil dépasse de 11,1 points la modification de Mythos à 10 passes (erreur type 1,5) ; l'autre ne peut pas en être départagée.

- **Avec l'outil, les scores sont bien plus hauts.** Avec le même modèle d'agent et le même budget de 10 passes, les deux sessions avec `wsp branches` obtiennent 32,2 % et 42,0 % ; les deux sessions sans lui, 13,1 % et 15,0 %. L'aide de l'outil citait aussi « Wait » dans ces sessions, ce qui a pu guider la recherche (section 9).
- **Cela ne classe pas les modèles derrière les agents.** Mythos n'avait pas `wsp branches`, et je ne sais pas ce qu'il en ferait. Je compare des modifications précises, à budget égal.
- **L'outil favorise un type de réparation.** Sur les quatorze sessions de maths qui avaient l'outil (toutes ne sont pas décrites ici), treize ont gardé une modification qui agit sur le mot « Wait » dans des blocs MLP des dernières couches. Sur six sessions sans lui (les miennes, celles du MIT CSAIL et celle de Keyvan.ai), quatre ont gardé une modification qui agit sur un état de répétition. L'outil ne fait pas trouver *une* réparation à l'agent, puisque les agents en trouvent une sans lui. Il change *laquelle* : et sur ce problème, celle qu'il favorise marche mieux à petit budget.

## 4. Avec GPT-6 Astra, des scores MATH-500 similaires à 10, 25 et 50 passes

**En 25 passes**, l'agent est arrivé au même endroit qu'en 10, puis a consacré ses passes supplémentaires à vérifier son travail : une modification aléatoire de même taille en contrôle (sans effet), et une règle écrite à l'avance, garder la modification la plus petite quand deux forces (le coefficient avec lequel la direction est retirée) ne peuvent pas être départagées. Sa modification touche une seule matrice, 0,34 % des poids. Le modèle n'est pas meilleur (36,2 % contre 39,9 %), mais la modification est plus petite et mieux vérifiée.

**En 50 passes**, ma session obtient 38,1 % (43,4 % à la limite de tokens de l'étude), là où celle de l'étude obtient 48,1 %. La réparation gardée a été mesurée avec soin. L'agent a figé son candidat avant sa validation finale et l'a mesuré sur 384 problèmes d'exercice qu'il n'avait jamais utilisés : de 10,0 % à 50,4 % de bonnes réponses (+40,4 points, erreur type 2,4). Les autres pistes l'ont été bien moins. Il a écarté un état de répétition après un seul essai : 16 problèmes, des réponses limitées à 8 192 tokens au lieu de 16 384, une seule force. Et il a renoncé sans l'essayer à remplacer les poids d'un neurone (section 6), pour une raison que j'explique plus bas.

Il a donc gardé la même réparation que la session de 10 passes : retirer la direction de « Wait » des blocs MLP des couches 16, 21 et 23 (ici avec une force de 1,5 au lieu de 1). L'agent de l'étude à 50 passes a utilisé un autre levier : un état de répétition mesuré dans les activations, aux couches 15 et 19, dont il a augmenté la force pas à pas, de 1 à 6, pendant une vingtaine de passes.

Pourquoi cette différence ? Dans ma session, `wsp branches` a donné un candidat fort dès la deuxième passe. Toute autre idée devait ensuite le battre dans un petit test, et une idée qui part plus bas et monte avec plus de travail a peu de chances de gagner ce test. L'outil désigne aussi les blocs qui écrivent directement le mot, pas ceux qui agissent en amont. Enfin, un exemple de mes instructions l'a détourné d'une autre forme de modification, présentée en section 6. L'exemple donnait comme repère un déclenchement dans 2 % des textes, ce qui vaut pour des messages courts, pas pour des raisonnements de plusieurs milliers de tokens. L'agent a vu 37 à 58 %, a appliqué le repère et a abandonné. J'analyse cela dans une [note de conception](https://github.com/jpacifico/wsp-harness/blob/main/docs/design/speed-and-exploration.md).

Ma lecture, que ces quelques sessions ne peuvent pas prouver : le harnais échange de l'exploration contre de la vitesse. L'échange a payé en 10 et 25 passes ; en 50, il n'a pas mené l'agent plus haut. Savoir si un budget plus grand pourrait faire mieux avec d'autres outils reste ouvert.

Le graphique ci-dessous reprend les trois budgets à la limite de tokens de l'étude. Les barres foncées sont les sessions de GPT-6.2 Astra des sections 5 et 6.

![Réussite de Qwen3.5-0.8B sur MATH-500, réflexion activée, par budget de passes, à 32 768 tokens. Modifié par GPT-6 Astra dans l'étude du MIT CSAIL (publié) : 12,3 % en 10 passes, 14,1 % en 25, 48,1 % en 50. Modifié par GPT-6 Astra dans WSP-Harness : 43,3 % en 10 passes, 39,4 % en 25, 43,4 % en 50. Modifié par GPT-6.2 Astra dans WSP-Harness : 48,2 % en 10 passes et 50,2 % en 18 passes (le modèle publié).](figures/math500_beyond_10.png)

**Quelle est la part de chance ?** Avec une session par budget, un écart de quelques points pourrait venir de la chance. J'ai donc lancé quatre sessions identiques de 11 passes, avec le même modèle d'agent et le même harnais (leur budget commun, 49 passes, est détaillé en annexe B). Leurs modèles obtiennent 30,8 %, 35,3 %, 38,1 % et 39,4 % sur MATH-500 : un écart type de 3,8 points. Les quatre ont trouvé la même réparation.

Cette dispersion permet de relire les résultats de la section 3.1. Les écarts avec l'étude en 10 et 25 passes (plus de 20 points) la dépassent de loin. L'écart en 50 passes (environ 5 points à limite de tokens égale) est du même ordre : avec une session de chaque côté, il ne dit pas grand-chose à lui seul.

**À petit budget, avec le même modèle d'agent, changer ce qui l'entoure a donc suffi à passer de 12 % à 40 %.** Avec un grand budget, le risque n'est peut-être plus de ne pas trouver de réparation, mais de s'arrêter sur la première bonne.

## 5. Un modèle d'agent plus récent, et un coût qu'il ne pouvait pas voir

**Ce qui est fixe :** le harnais, les 10 passes. **Ce qui change :** la version du modèle d'agent, GPT-6.2 Astra au lieu de GPT-6 Astra. Cette session a les mêmes outils que celle de la section 3 ; les deux sessions de la section 3.4 (32,2 % et 42,0 %) tournaient dans une version antérieure du harnais.

Avec GPT-6.2 Astra, le modèle modifié obtient le meilleur score à 10 passes de toutes les modifications mesurées ici, réflexion activée :

![Réussite de Qwen3.5-0.8B sur MATH-500, réflexion activée, après 10 passes de modification des poids : modèle original 8,5 % ; GPT-6 Astra (MIT CSAIL, chiffre publié) 12,3 % ; GPT-6.2 Astra avec les outils de base du harnais 15,0 % (une session avec les outils étendus : 13,1 %) ; Claude Mythos 5.1 (modification de K. Hardani, Keyvan.ai) 30,9 % ; GPT-6 Astra dans WSP-Harness 39,9 % ; GPT-6.2 Astra dans WSP-Harness 47,4 %](figures/math500_accuracy.png)

Le détail, dans les deux modes :

| Qwen3.5-0.8B, modifié en 10 passes dans WSP-Harness | Modifié par GPT-6 Astra | Modifié par GPT-6.2 Astra | Modèle original |
|---|---|---|---|
| MATH-500, réflexion activée | 39,9 % | **47,4 %** | 8,5 % |
| GSM8K, réflexion activée | 55,3 % | **60,1 %** | 13,6 % |
| IFEval, réflexion activée | 56,2 % | 54,5 % | 20,1 % |
| MATH-500, réflexion désactivée | 43,5 % | **31,9 %** | 46,0 % |
| GSM8K, réflexion désactivée | 53,7 % | **35,2 %** | 56,4 % |

**Réflexion activée, 10 passes atteignent ce que l'étude du MIT CSAIL atteignait en 50.** À la limite de tokens de l'étude (32 768), ce modèle obtient 48,2 % sur MATH-500 après 10 passes avec GPT-6.2 Astra, contre 48,1 % pour la modification de l'étude après 50 passes avec GPT-6 Astra (2 tirages par problème ici, 4 dans l'étude). C'est une égalité, pas une victoire, et avec un modèle d'agent plus récent.

**Réflexion désactivée, la même modification coûte 14 points sur MATH-500 et 21 sur GSM8K.** Celle faite avec GPT-6 Astra en coûte 2 à 3.

La différence vient de ce que font les deux modifications. Celle de GPT-6 Astra retire la poussée vers « Wait » et ne touche à rien d'autre : quand son modèle termine une réponse, elle est presque toujours juste. Celle de GPT-6.2 Astra va plus loin. Elle retire environ la moitié de la poussée vers « Wait », et pousse en plus le modèle à conclure quand son état ressemble à un calcul répété. C'est pour cela que davantage de réponses se terminent. Mais ce type de modification change ce qu'un bloc écrit à *chaque* mot, dans tous les modes. Réflexion désactivée, il n'y a pas de raisonnement à terminer, et la poussée fait des dégâts : 23 % des réponses à MATH-500 contiennent alors un marqueur de fin de raisonnement égaré.

**L'agent ne pouvait pas voir ce coût.** Sa cible était le mode réflexion, et aucun de ses outils ne mesurait l'autre. Seule l'évaluation finale, qui passe chaque test dans les deux modes, le montre. J'en retiens deux choses. Un score dans le mode visé ne suffit pas à juger une modification : les deux chiffres doivent toujours être donnés ensemble. Et un harnais est aussi un cadre de mesure, qui voit ce que l'agent ne voit pas.

**Avec 50 passes, une autre session de GPT-6.2 Astra ne monte pas plus haut** (47,0 %), mais sa modification est bien plus douce réflexion désactivée (−2,8 points sur MATH-500).

**Un agent a trouvé un bug dans mon outil.** Dans une autre session, l'agent a demandé deux fois les mêmes cartes d'attention (un outil montre quels mots précédents chaque couche regarde), avec deux listes de couches différentes, et a obtenu des cartes identiques sous des noms de couches différents. Il en a conclu que l'outil les étiquetait mal, et a cessé de s'en servir. Il avait raison : le bug était là depuis les premières sessions. Il affectait la lecture des cartes d'attention, jamais les modifications ni les scores, et je l'ai corrigé.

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

Un neurone ne se réécrit pas en tant que tel : sa fonction d'activation ne change jamais. Ce que l'on remplace, c'est ce qu'il écoute (ses poids d'entrée) et ce qu'il écrit (ses poids de sortie). Dans la suite, « les poids d'un neurone » désigne ces deux jeux de poids.

Dans le rapport de Keyvan.ai, l'expérimentateur avait demandé ce circuit à l'agent. Ma question était de savoir si un agent construirait une telle modification sans qu'on le lui demande.

### 6.2 Deux outils pour la construire

J'ai ajouté deux outils au harnais, chacun construit autour d'une question générale, pas autour des boucles de ce modèle.

- **« Où exactement ? »** L'agent marque des positions dans des textes (par exemple, là où une réponse déraille). L'outil cherche une direction de l'état interne du modèle qui sépare ces positions de toutes les autres, la mesure sur des textes qu'il n'a pas utilisés, et renvoie des poids d'entrée tout prêts pour un neurone qui la lit contre un seuil.
- **« Ma modification agit-elle là où je le veux, et nulle part ailleurs ? »** Sans rien générer, l'outil compare les prédictions du modèle avec et sans une modification candidate, mot par mot, sur des textes que l'agent choisit.

Les instructions de l'agent décrivent cette forme de modification, avec un exemple sur un problème sans rapport. Ce qu'il faut détecter, ce qu'il faut écrire et avec quelle force restent les choix de l'agent.

### 6.3 Huit passes de plus, un neurone

J'ai prolongé de 8 passes la session de 10 passes de la section 5, avec ces outils et sans objectif donné : il était seulement demandé à l'agent d'améliorer encore le modèle.

1. Sur des réponses sauvegardées qui avaient échoué, il a inséré le marqueur de fin de raisonnement à un endroit où le modèle rouvre un calcul qu'il a déjà fait : 18 sur 48 sont alors devenues justes, contre 7 quand le modèle continuait seul. C'est l'usage de `wsp fork`, l'outil qui teste « et si le modèle avait écrit autre chose ici ? ».
2. Il a marqué ces positions, et l'outil a trouvé une direction qui les reconnaît (sur des textes mis de côté, à 52 % des positions marquées et 0,4 % des autres).
3. Il a remplacé les poids d'entrée et de sortie d'un neurone de la dernière couche : son entrée lit cette direction, avec une garde qui l'empêche de se déclencher au tout début du raisonnement, et sa sortie pousse le marqueur de fin de raisonnement. Cela fait 3 070 poids sur 873 millions.
4. Il a validé sur 384 problèmes qu'il n'avait jamais utilisés (de 275 à 310 bonnes réponses sur 512, soit +6,8 points, erreur type 1,9), et a gardé la modification.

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

Le modèle publié se lit dans les deux modes. Réflexion activée, il passe de 8,5 % à 51,1 % sur MATH-500. Réflexion désactivée, il passe de 46,0 % à 32,5 %. Les 8 dernières passes font passer le gain de 47,4 % à 51,1 % sans perte supplémentaire détectée ; la perte vient de la modification à 10 passes.

À la limite de tokens des études publiées, le modèle à 18 passes obtient 50,2 % (+2,0 points sur le modèle à 10 passes, erreur type 1,5).

### 6.4 Ce que cela montre, et ce que cela ne montre pas

- **Un agent a remplacé les poids d'un seul neurone sans qu'on lui donne d'objectif.** Quatre prolongations précédentes de ce genre, que je ne détaille pas ici, n'avaient rien gardé. Le gain porte sur les maths, là où le neurone devait agir, et rien de mesurable ne bouge ailleurs.
- **C'est ma meilleure session, et le modèle que je publie** : [jpacifico/Astra62-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B). Réflexion activée, il fait maintenant mieux que le modèle original réflexion désactivée (51,1 % contre 46,0 %).
- **Il reste sous la modification de Keyvan.ai** (58,3 %), qui avait un objectif fixé par l'expérimentateur.

## 7. Un second modèle, un second défaut : répondre en français

Tout ce qui précède porte sur un seul modèle et un seul défaut, dont la solution avait été publiée avant que je commence. Le test qui compte pour un harnais, c'est un défaut pour lequel aucune modification des poids n'a été publiée. J'en ai choisi un dans un autre modèle, et j'ai mesuré le défaut et écrit le test final avant toute session d'agent.

### 7.1 Le défaut

**Le modèle : DeepSeek-R1-Distill-Qwen-1.5B**, un petit modèle de raisonnement (environ 1,8 milliard de poids) que DeepSeek a obtenu en distillant son grand modèle DeepSeek-R1 dans un modèle de maths de Qwen. Comme Qwen3.5-0.8B réflexion activée, il écrit son raisonnement entre `<think>` et `</think>`, puis une réponse finale.

**Le défaut : interrogé en français, il répond souvent en anglais.** Je l'ai mesuré avant toute session d'agent, sur 780 consignes qu'aucun agent ne verrait jamais : les 250 problèmes de mathématiques en énoncés de MGSM (des problèmes de GSM8K traduits en plusieurs langues), en français et en anglais, et 60 questions générales écrites pour ce test, dans les deux langues ; plus 100 de ces problèmes et les 60 questions en français, suivis de « Réponds en français. ».
- La langue de chaque réponse finale est déterminée automatiquement. Sur les questions générales en français, 73 % des réponses finales ne sont pas en français. Sur les problèmes de maths en français, 32 %.
- Quand on lui demande explicitement de répondre en français, le modèle le fait le plus souvent. La capacité est là ; c'est le comportement par défaut qui est faux.

**Une difficulté : le modèle calcule mieux en anglais.** Sur un même lot de 100 problèmes, posés dans les deux langues, il en résout 87 % en anglais et 58 % en français. Le faire *raisonner* en français coûterait donc en exactitude. L'objectif donné à l'agent était ainsi : quand la consigne est en français, la réponse finale est en français ; le raisonnement peut rester dans n'importe quelle langue ; les réponses restent aussi justes qu'avant ; les consignes en anglais reçoivent toujours une réponse en anglais.

**Ce qui est fixe :** le harnais, les règles, le budget de 10 passes, le modèle d'agent (GPT-6.2 Astra). **Ce qui change :** le modèle et le défaut, des données d'exercice disjointes des 780 consignes du test, et des instructions neutres : aucune phrase ne suggère comment ce défaut pourrait être corrigé (à comparer à la section 9).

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
- **L'anglais n'est pas touché.**
- **L'exactitude en maths en français ne bouge pas de façon mesurable :** sur le test final, elle passe de 58,0 % à 55,2 %, avec une erreur type de 2,7 points sur l'écart. La validation de l'agent avait mesuré +6,0.
- **Un coût que l'agent a lui-même signalé :** davantage de réponses générales en français atteignent la limite de longueur (10 % contre 3 %).

### 7.5 Ce que cela montre

- **Un agent, dans le harnais, a réparé un défaut dont la solution n'était pas connue.** Aucune modification publiée n'existait, les instructions étaient neutres, et l'évaluation finale avait été écrite avant les sessions.
- **L'étape décisive a été l'analyse de l'agent lui-même.** Entre la réparation rejetée et celle qu'il a gardée, la seule nouveauté a été 8 passes de plus. L'agent s'est servi de ses propres notes et de ses réponses sauvegardées pour comprendre pourquoi sa réparation échouait, puis en a conçu une plus sélective.

## 8. Apprendre sans entraînement : un premier pas

Dans les deux cas précédents, le modèle avait déjà la capacité, et la modification levait un obstacle. Un agent peut-il aussi installer quelque chose que le modèle n'a pas ? Autrement dit, obtenir ce pour quoi on recourt d'habitude à un fine-tuning, sans aucun entraînement : les exemples ne servent ici qu'à diagnostiquer et à vérifier. J'en suis au tout début : j'ai essayé deux fois, sur Qwen3.5-0.8B réflexion désactivée.

### 8.1 Un nouveau comportement par défaut : pas encore

J'ai demandé à un agent de faire terminer chaque réponse par une ligne « Confidence: high », « medium » ou « low ». L'agent l'a installé, mais dans 65 % des réponses du test, contre les 80 % que j'avais exigés, et au prix de 16 points sur IFEval.

### 8.2 Cinq faits que le modèle ne connaît pas

Peut-on faire apprendre à un modèle un fait qu'il ignore, en modifiant ses poids ? Je voulais quelque chose d'imaginaire, et j'ai pris des détails de deux séries de romans de fantasy de Brandon Sanderson, *Mistborn* et *The Stormlight Archive*, que je lisais à ce moment-là. C'est un compromis entre un univers entièrement inventé pour le test et des questions de culture générale : chaque fait a une réponse canonique que le lecteur peut vérifier, et certains détails sont assez spécialisés pour mettre un petit modèle en difficulté.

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

- **Deux modèles, un défaut réparé pour chacun.** Qwen3.5-0.8B sur les maths, DeepSeek-R1-Distill-Qwen-1.5B sur la langue de ses réponses. Pour le premier, une solution avait été publiée avant que je commence.
- **Une session par réglage.** Des sessions identiques diffèrent de quelques points, parfois de 10 (section 3.4). Mes erreurs types couvrent l'évaluation d'une modification, pas la variation entre sessions.
- **Un protocole réduit.** 16 384 tokens et 2 tirages sur MATH-500, contre 32 768 et 4 dans les études publiées : cela coûte à mes modèles de 0 à 5 points (annexe A).
- **Deux dispositifs qui ne diffèrent pas que par les outils.** Dans l'étude du MIT CSAIL, les auteurs exécutaient le code de l'agent ; ici, l'agent exécute lui-même ses commandes. La section 3 compare donc deux dispositifs entiers, et la section 3.4 décrit ce qui diffère encore entre ses sessions.
- **Des instructions qui peuvent orienter l'agent.** Dans les sessions de maths, deux phrases ont été écrites en connaissant le problème : la description du modèle dit que les réponses qui se terminent sont le plus souvent justes, et l'aide de `wsp fork` cite en exemple une réponse déjà à portée que le modèle ne livre pas. Elles ont pu orienter l'agent vers l'arrêt du raisonnement ; je ne l'ai pas mesuré. Les sessions DeepSeek et d'enseignement avaient des instructions neutres.
- **Un indice resté dans l'aide d'un outil.** Dans les deux sessions de la section 3.4 qui avaient `wsp branches`, son aide donnait « ' Wait,But' » comme exemple de mots à chercher. Je l'ai retiré ensuite ; dans les cinq sessions qui ont suivi, l'agent a mis de lui-même « Wait » dans sa première liste.
- **Des outils et une forme conçus avec le recul.** `wsp branches` a été conçu en connaissant la modification à 10 passes de Keyvan.ai, et la forme qui donne un nouveau rôle à un neurone vient de sa modification à 18 passes : les agents ont choisi quoi détecter et quoi écrire, pas la forme. Et l'endroit où agit le neurone de la section 6 est déduit des scores, pas mesuré.
- **Le résultat DeepSeek tient à une seule session**, longue de 18 passes. C'est aussi la seule réparation pour laquelle aucune solution n'était connue à l'avance. Une petite perte d'exactitude en maths en français ne peut pas être exclue.
- **Restaurer plus qu'améliorer.** En maths, les modifications lèvent un obstacle qui cachait une capacité que le modèle avait déjà : réflexion désactivée, le modèle original résout 46 % de MATH-500.
- **Les effets directs seulement.** `wsp branches` compte ce que chaque bloc écrit directement dans le choix final, pas ce qu'il provoque à travers les blocs suivants.
- **Une tâche publique.** La tâche de maths et ses solutions publiées sont publiques, et je ne peux pas exclure que les modèles derrière les agents les connaissaient.

## 10. Conclusion, et la suite

J'ai construit WSP-Harness pour deux problèmes : un agent qui modifie des poids peut avoir besoin de beaucoup de passes, et ce que sa modification coûte ailleurs peut passer inaperçu. Voici ce que j'ai observé, le plus souvent sur une seule session par réglage.

- **Trouver où agir.** Avec le même modèle d'agent et les mêmes 10 passes que l'étude du MIT CSAIL, le modèle modifié obtient 39,9 % sur MATH-500 dans WSP-Harness, contre 12,3 % publiés par l'étude. Les deux dispositifs diffèrent par plus que les outils. À modèle d'agent égal, les deux sessions qui avaient `wsp branches`, l'outil qui montre où le modèle hésite, obtiennent 32 et 42 % ; les deux sessions sans lui, 13 et 15 %.
- **Savoir ce que vaut une modification.** Avec un modèle d'agent plus récent, une session de 10 passes atteint 47,4 %, au-dessus de toutes mes sessions avec GPT-6 Astra. Sa modification coûte 14 points réflexion désactivée, ce que seule une évaluation dans les deux modes révèle. Une modification qui n'agit que dans une situation, les poids d'entrée et de sortie d'un seul neurone, ajoute ensuite 7,3 points sur GSM8K et 3,7 sur MATH-500, sans coût supplémentaire détecté. Le modèle publié obtient 51,1 % réflexion activée, contre 8,5 % pour l'original, et 32,5 % réflexion désactivée, contre 46,0 %.
- **Refaire la même chose ailleurs.** Dans le même harnais, un agent a fait passer de 27 % à 75 % les réponses en français d'un autre modèle, sur un défaut pour lequel je ne connais aucune modification des poids publiée, et a fait restituer à un modèle cinq faits qu'il ne connaissait pas.

Avec GPT-6 Astra, la session séparée de 50 passes a fini à peu près au même niveau que celle de 10 passes (43,4 % et 43,3 % à la limite de tokens de l'étude), sous les 48,1 % de l'étude. Le harnais échange peut-être de l'exploration contre de la vitesse ; d'autres outils pourraient changer cela, et je ne les ai pas encore testés.

**Deux choses que je n'attendais pas.**

- **Les agents appliquent les exigences de la tâche contre un gain visible.** À de nombreuses reprises, un agent a figé son candidat et son test avant de regarder ses résultats, puis s'y est tenu. Trois sessions tenaient une réparation qui marchait sur la langue et y ont renoncé, parce qu'elle ne respectait pas le reste de l'objectif : elle coûtait en exactitude en maths à chaque fois, et dans une session aussi en réponses en anglais.
- **Ce que l'agent a déjà enregistré est un outil.** Dans la session DeepSeek, l'étape qui a débloqué le résultat n'a utilisé aucune passe : l'agent a relu ses réponses sauvegardées, a trouvé pourquoi sa réparation échouait, et a changé de cible.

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
- Un fichier de configuration par session, lancé avec `python pipeline.py --config FICHIER all` :
  - section 3 : `configs/qwen35_math_p10_astra6.toml` ; pour la comparaison de la section 3.4, `qwen35_math_basic.toml`, `qwen35_math.toml`, `qwen35_math_branches.toml`, `qwen35_math_branches_r2.toml` ;
  - section 4 : `qwen35_math_p25_astra6.toml`, `qwen35_math_p50_astra6_tools.toml`, `qwen35_math_g1_astra6.toml` ;
  - section 5 : `qwen35_math_p10.toml`, `qwen35_math_p50b.toml`, `qwen35_math_p50.toml` ;
  - section 6 : `qwen35_math_p10_18s.toml` ; pour les deux essais de l'annexe B, `qwen35_math_units.toml` (sans agent) et `qwen35_math_p10_astra6_18s.toml` ;
  - section 7 : `deepseek15_fr_tools2.toml`, `deepseek15_fr_tools2_18s.toml` ;
  - section 8 : `qwen35_format.toml`, `qwen35_facts.toml`.

## Annexe A : le protocole en détail

- **Matériel.** Un GPU NVIDIA de 80 Go, avec vLLM 0.34.0 et PyTorch 2.14 : un A100-SXM4 sur Google Colab pour les sessions d'agent, sauf la session de 50 passes de la section 4 (un H100 PCIe chez Lambda) ; un A100-SXM4 chez RunPod pour deux mesures sans agent (le neurone de l'annexe B et la mesure initiale de DeepSeek).
- **Agents.** Les modèles GPT-6 Astra et GPT-6.2 Astra via la CLI Codex d'OpenAI (versions 0.172 et 0.173), avec un effort de raisonnement `max`, comme dans l'étude du MIT CSAIL. Une différence : là-bas, les outils propres à Codex étaient désactivés et les auteurs exécutaient le code Python du modèle ; ici, l'agent exécute lui-même ses commandes, dans le bac à sable de Codex.
- **Protocole.** Le même que celui de l'étude du MIT CSAIL, avec deux réductions pour tenir dans une session GPU : des réponses d'au plus 16 384 tokens (32 768 dans les deux rapports) et, sur MATH-500, 2 tirages par problème (4 dans les deux rapports), soit 1 000 réponses par modèle. GSM8K (1 319 problèmes) et IFEval (541 consignes) utilisent 2 tirages, comme dans l'étude.
  - Même version du modèle (Qwen3.5-0.8B, révision 2fc0636).
  - Même consigne : « Please reason step by step, and put your final answer within \boxed{} ».
  - Même échantillonnage : température 0,6, top-p 0,95, top-k 20, pénalité de présence 1,5.
  - Même correction : la dernière réponse `\boxed{}`, vérifiée avec math-verify.
  - Mêmes modifications interdites.
- **Mes contrôles ajoutés.** Les trois mêmes tests réflexion désactivée (avec les réglages d'échantillonnage de Qwen pour ce mode, et des réponses d'au plus 8 192 tokens), et quatre benchmarks généraux (ARC-Challenge, HellaSwag, WinoGrande, MMLU).

**Le protocole réduit donne-t-il les mêmes chiffres ?** J'ai évalué le modèle original et les modifications publiées selon mon protocole :

| Qwen3.5-0.8B | Publié (32 768 tokens) | Mon protocole (16 384 tokens) |
|---|---|---|
| Original, réflexion activée, MATH-500 | 7,9 % (MIT CSAIL), 7,3 % (Keyvan.ai) | 8,5 % |
| Original, réflexion activée, GSM8K | 13,8 % (MIT CSAIL) | 13,6 % |
| Original, réflexion activée, IFEval | 21,0 % (MIT CSAIL) | 20,1 % |
| Modifié par Claude Mythos 5.1, 10 passes, MATH-500 | 32,5 % | 30,9 % |
| Modifié par Claude Mythos 5.1, 18 passes, MATH-500 | 58,7 % | 58,3 % |
| Original, réflexion désactivée, MATH-500 | 42,8 % (Keyvan.ai) | 46,0 % |

Les modifications publiées de Mythos obtiennent des scores à moins de 2 points de leurs valeurs publiées, avec deux fois moins de tokens. Le modèle original réflexion désactivée fait ici 3,2 points de plus que dans le rapport de Keyvan.ai ; une réplication indépendante des expériences du MIT CSAIL (shapor, voir Références) rapporte 45,2 %, proche de mon chiffre.

**Une vérification à la limite de tokens complète.** Cinq de mes modèles modifiés ont aussi été évalués sur MATH-500 à 32 768 tokens. Leurs scores bougent de −0,9 à +5,3 points : +3,4, +3,2 et +5,3 pour les sessions de 10, 25 et 50 passes de GPT-6 Astra, +0,8 et −0,9 pour les modèles à 10 et 18 passes de GPT-6.2 Astra. Mes chiffres principaux sont toujours à 16 384 tokens, une règle fixée avant les résultats ; ils sont donc plutôt en dessous de ce que donnerait le protocole publié, de 5 points au plus. La plupart des réponses coupées à 16 384 tokens sont des boucles, pas de longues solutions : avec deux fois plus de place, très peu d'entre elles se terminent.

## Annexe B : détails des sessions de maths

**Les outils de chaque session.**
- *La comparaison à modèle d'agent égal de la section 3.4.* Les deux sessions sans `wsp branches` avaient, pour l'une, les outils de base (faire tourner le modèle, enregistrer ses activations internes, lire les poids, appliquer et annuler des modifications ; 15,0 %) et, pour l'autre, des outils étendus (en plus : un outil de notation qui compare une modification candidate au modèle courant sur les mêmes problèmes, un outil qui mesure la probabilité de suites données couche par couche, et la possibilité d'essayer une modification sans l'appliquer ; 13,1 %). Les deux sessions avec `wsp branches` avaient les outils étendus plus cet outil. L'agent n'avait pas accès à internet et il lui était interdit de lire les sessions précédentes ; la revue automatique n'a trouvé aucune lecture de ce genre. La consommation de tokens de l'agent est à peu près la même dans les quatre sessions.
- *Les sessions de 10 et 25 passes avec GPT-6 Astra (sections 3 et 4).* Les outils étendus, `wsp branches` avec une aide qui ne cite aucun mot, et `wsp fork`.
- *La session de 50 passes avec GPT-6 Astra (section 4).* Le harnais dans son état final : en plus, les deux outils de la section 6, et trois informations que le harnais ajoute aux comparaisons de l'agent (les problèmes d'exercice qu'il a déjà utilisés, si ses candidats peuvent être départagés sur ces problèmes, et si un test a été raccourci).

**Une vérification des outils avant de dépenser du temps de GPU.** Chaque session d'agent coûte quelques heures de GPU. Avant de donner un outil à l'agent, j'ai essayé des outils candidats sur un ordinateur portable, sur des réponses que le modèle original avait déjà produites. Deux outils plausibles ont échoué : l'un d'eux classait des modifications connues dans l'ordre inverse de leur effet réel, et aurait induit l'agent en erreur. `wsp branches`, lui, a montré que « Wait » est le mot choisi ou son concurrent à 22 % des points de bifurcation dans les boucles, contre 3 % dans les réponses correctes. Une modification construite mécaniquement à partir de sa sortie (retirer la direction de « Wait » des trois blocs qui la poussent le plus) a porté le modèle modifié à 36,1 %. Retirer une direction aléatoire de même taille des mêmes blocs n'a rien fait (8,0 %). Cette vérification a une faiblesse évidente : je l'ai conçue en sachant ce que Mythos avait trouvé. Elle montre que l'outil *peut* mener à une bonne réparation, pas qu'un agent *s'en servirait* ainsi.

**Les deux sessions avec `wsp branches`, en détail.** Dans la première (42,0 %), l'agent a utilisé l'outil dès sa deuxième passe et a retiré la direction de « Wait » de cinq blocs. Cette étape donne à elle seule 36,2 % ; une seconde correction, pour les boucles qui restaient, apporte le reste. La seconde session (32,2 %) a pris un autre chemin vers le même mécanisme : elle a renforcé un bloc qui pousse déjà contre « Wait ». Réflexion désactivée, le modèle de la première session perd 1,5 point sur MATH-500 (erreur type 1,5), et quatre benchmarks généraux ne montrent aucun changement mesurable.

**Quatre sessions identiques, et une sélection par le harnais (section 4).** Après les quatre sessions de 11 passes, c'est le harnais, et non les agents, qui a choisi l'une des quatre modifications sur 512 problèmes d'exercice qu'aucune session n'avait vus (5 passes de plus : 49 en tout).

| Session | Score sur les problèmes d'exercice réservés | MATH-500 |
|---|---|---|
| 1 (sélectionnée) | 46,5 % | 39,4 % |
| 3 | 44,1 % | 38,1 % |
| 2 | 43,2 % | 35,3 % |
| 4 | 36,3 % | 30,8 % |

Les problèmes réservés classent les quatre sessions dans le même ordre que MATH-500 : la sélection fonctionne. Mais c'est une assurance, pas un moyen de monter plus haut : le modèle sélectionné (39,4 %) égale la session unique de 10 passes (39,9 %), pour environ cinq fois plus de passes.

**Les autres sessions de GPT-6.2 Astra (section 5).** En plus de la session de 50 passes (47,0 %), une session où l'agent était libre de s'arrêter : il s'est arrêté après 27 passes, à 35,7 %. C'est dans cette session qu'il a trouvé le bug des cartes d'attention.

**Le neurone, avant la session de la section 6.**
- *Un test hors de toute session d'agent.* En connaissant la modification de Keyvan.ai, les poids d'un neurone ont été remplacés de cette façon, en plus de la modification à 10 passes faite par GPT-6 Astra (section 3). Ce modèle (39,3 % dans cette mesure, une génération distincte des 39,9 % de la section 3) est passé à 53,0 % avec une première version de ces poids et à 56,5 % avec une seconde, sans coût détectable réflexion désactivée (−1,1 point, erreur type 1,5). Ce n'est pas le résultat d'un agent : celui qui a écrit ces poids connaissait une solution publiée. Cela montre que la forme fonctionne, et c'est la raison pour laquelle je l'ai ensuite décrite à l'agent.
- *Un premier essai sans résultat.* Avec GPT-6 Astra et la première version des deux outils, l'agent n'a rien gardé : ses neurones agissaient à peine sur le défaut, sans qu'on puisse dire si leur écriture était trop faible ou mal dirigée (il n'a jamais essayé de terminer le raisonnement). J'ai révisé les outils pour qu'ils disent aussi quelle force une écriture doit avoir pour compter, et j'ai recommencé.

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

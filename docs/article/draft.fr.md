<!--
Traduction de travail de draft.md, pour relecture uniquement. L'article est publié en anglais : draft.md fait foi.
Règles d'écriture : présenter chaque acteur et chaque notion avant de s'en servir ; toujours nommer le modèle ET le mode
(original ou modifié ; réflexion activée ou désactivée) ; aucun raccourci propre au projet.
-->

# Attiser les étincelles de la programmation dans l'espace des poids

**WSP-Harness est un harnais ouvert pour des agents IA qui modifient les poids d'un modèle sans entraînement : des outils pensés pour trouver plus vite où agir, et un cadre strict pour mesurer ce que vaut chaque modification. Avec lui, Qwen3.5-0.8B passe de 8,5 % à 51 % sur MATH-500, et les mêmes outils ont servi à faire mieux répondre un modèle en français et à enseigner des faits nouveaux.**

💻 [Code](https://github.com/jpacifico/wsp-harness) | 🤗 Modèles : [maths](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B), [français](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French), [faits](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere)

## En bref

Certains agents d'IA savent désormais corriger un défaut d'un autre modèle en lisant ses poids et en modifiant quelques-uns à la main, sans aucun entraînement. C'est la **programmation dans l'espace des poids** (*weight-space programming*).

En novembre 2026, une étude du MIT CSAIL a montré que c'était possible. Son protocole pose aussi la règle du jeu : l'agent ne peut faire tourner le modèle que par lots, appelés *passes*, dont le nombre est fixé à l'avance (section 1.2). Avec un premier budget de 10 passes, le modèle GPT-6 Astra, utilisé comme agent via la CLI Codex d'OpenAI, a fait passer le modèle modifié d'environ 8 % à 12,3 % sur des problèmes de mathématiques de compétition (MATH-500). Cinq jours plus tard, un rapport de Keyvan.ai a repris la même tâche, à budget égal, avec un agent animé par Claude Mythos 5.1 d'Anthropic : le modèle modifié a atteint 32,5 %. Les deux études ont ensuite accordé davantage de passes à leur agent, pour atteindre 48,1 % en 50 passes (MIT CSAIL) et 58,7 % en 18 passes avec un objectif fixé par l'expérimentateur (Keyvan.ai).

Un agent sait donc réparer un modèle en modifiant ses poids. Mais cela peut demander beaucoup de passes : dans l'étude du MIT CSAIL, l'agent n'améliorait presque pas le modèle avec 10 ou 25 passes, et a atteint 48,1 % avec 50. Et ce qu'une modification coûte ailleurs peut passer inaperçu. **J'ai construit WSP-Harness, un harnais ouvert, pour ces deux problèmes : des outils pensés pour aider l'agent à trouver plus vite où agir, et un cadre de mesure strict, hors de portée de l'agent.** Je m'en suis servi pour faire tourner de nombreuses fois la tâche de l'étude du MIT CSAIL, en changeant une chose à la fois, pour voir dans quelles conditions l'agent réussit. Puis je l'ai essayé sur un autre modèle et un autre défaut.

- **Le harnais.** Avec le modèle d'agent de l'étude (GPT-6 Astra) et ses budgets, le modèle modifié atteint 39,9 % en 10 passes et 36,2 % en 25, contre 12,3 % et 14,1 % dans l'étude. En 50 passes, il reste au même niveau, 38,1 % (43,4 % à la limite de tokens de l'étude), sous les 48,1 % de l'étude.
- **Les outils.** Le harnais donne à l'agent des outils pour chercher où agir : où le modèle hésite entre deux mots et quels blocs du réseau font pencher la balance (`wsp branches`), ce qui se serait passé si le modèle avait écrit autre chose à un endroit donné (`wsp fork`), où se trouve une situation précise dans l'état interne du modèle, et ce qu'une modification change mot par mot. L'effet du premier a été mesuré dans une comparaison contrôlée (même modèle d'agent, mêmes 10 passes) : le modèle modifié atteint 13 et 15 % sans lui, 32 et 42 % avec lui.
- **Un modèle d'agent plus récent.** Avec GPT-6.2 Astra, le modèle modifié atteint 47,4 % en 10 passes, le niveau que l'étude du MIT CSAIL atteignait en 50. Mais cette modification coûte 14 points quand le modèle est utilisé réflexion désactivée : un coût que l'agent ne pouvait pas voir, et que mon évaluation montre.
- **Une modification plus fine.** Avec des outils pour construire une modification qui n'agit que dans une situation choisie, l'agent a remplacé les poids d'entrée et de sortie d'un seul neurone. Le modèle modifié atteint 51,1 % sur MATH-500 et 67,4 % sur un second test de mathématiques, GSM8K, sans coût mesurable ailleurs. C'est ma meilleure session, et le modèle que je publie.
- **Un second modèle, un défaut que personne n'avait résolu.** DeepSeek-R1-Distill-Qwen-1.5B, interrogé en français, répond souvent en anglais. Après avoir rejeté trois fois sa propre réparation parce qu'elle coûtait en exactitude, l'agent a compris pourquoi, et a construit une modification de 27 641 poids : sur des questions qu'il n'a jamais vues, les réponses finales en français passent de 27 % à 75 % sur les questions générales, sans toucher à l'anglais et sans perte d'exactitude mesurable.
- **Enseigner, un premier pas.** Chargé d'apprendre à un modèle cinq faits qu'il ne connaissait pas, l'agent a obtenu qu'il les restitue : 80 % de bonnes réponses sur de nouvelles formulations, contre 2 %. Le modèle restitue les faits ; il ne sait pas encore s'en servir.

Cet article explique le cadre, le harnais, ces résultats et leurs limites.

## Les résultats clés en un coup d'œil

![Réussite de Qwen3.5-0.8B sur MATH-500, réflexion activée, après 10 passes de modification des poids : modèle original 8,5 % ; GPT-6 Astra (MIT CSAIL, chiffre publié) 12,3 % ; GPT-6.2 Astra avec les outils de base du harnais 15,0 % (une session avec les outils étendus : 13,1 %) ; Claude Mythos 5.1 (modification de K. Hardani, Keyvan.ai) 30,9 % ; GPT-6 Astra dans WSP-Harness 39,9 % ; GPT-6.2 Astra dans WSP-Harness 47,4 %](figures/math500_accuracy.png)

![Réussite de Qwen3.5-0.8B sur MATH-500, réflexion activée, par budget de passes, à 32 768 tokens. Modifié par GPT-6 Astra dans l'étude du MIT CSAIL (publié) : 12,3 % en 10 passes, 14,1 % en 25, 48,1 % en 50. Modifié par GPT-6 Astra dans WSP-Harness : 43,3 % en 10 passes, 39,4 % en 25, 43,4 % en 50. Modifié par GPT-6.2 Astra dans WSP-Harness : 48,2 % en 10 passes et 50,2 % en 18 passes (le modèle publié).](figures/math500_beyond_10.png)


Chaque score de cet article est celui d'un modèle étudié, Qwen3.5-0.8B ou, dans la section 7, DeepSeek-R1-Distill-Qwen-1.5B : original, ou modifié par un agent animé par l'un de trois modèles de langage (GPT-6 Astra, GPT-6.2 Astra ou Claude Mythos 5.1). Sauf mention contraire, les chiffres portent sur MATH-500 réflexion activée, avec 1 000 réponses par modèle, et chaque comparaison au sein de mon protocole est faite sur les mêmes questions. Les scores publiés sont signalés comme tels. L'*erreur type* mesure l'incertitude d'un score due au choix des questions et des tirages ; un écart supérieur à environ deux erreurs types a très peu de chances de venir de cette seule source. Elle ne dit rien de la variation d'une session d'agent à l'autre : sauf mention contraire, chaque réglage n'a été lancé qu'une fois.

1. **Même modèle d'agent, même budget, un autre harnais.** GPT-6 Astra est le modèle d'agent de l'étude du MIT CSAIL. Dans WSP-Harness, le modèle qu'il modifie fait mieux en 10 et 25 passes, et moins bien en 50. GSM8K et IFEval montrent le même schéma (section 4).

   | Budget | Étude du MIT CSAIL (publié) | WSP-Harness | WSP-Harness, à la limite de tokens de l'étude |
   |---|---|---|---|
   | 10 passes | 12,3 % | 39,9 % | 43,3 % |
   | 25 passes | 14,1 % | 36,2 % | 39,4 % |
   | 50 passes | 48,1 % | 38,1 % | 43,4 % |

2. **Un outil change l'issue.** En 10 passes et avec le même modèle d'agent (GPT-6.2 Astra), le modèle modifié obtient 13,1 % et 15,0 % sans `wsp branches`, et 32,2 % et 42,0 % avec. Chaque session avec l'outil bat chaque session sans, de 17 à 29 points. Les deux égalent ou dépassent la modification publiée de Claude Mythos 5.1 à 10 passes (30,9 % selon mon protocole).
3. **Un modèle d'agent plus récent va plus loin, avec un coût qu'il ne pouvait pas voir.** Avec GPT-6.2 Astra et le harnais actuel, 10 passes donnent 47,4 % (48,2 % à la limite de tokens de l'étude du MIT CSAIL, qui atteignait 48,1 % en 50 passes : une égalité, avec un modèle d'agent plus récent). Mais réflexion désactivée, ce modèle modifié tombe à 31,9 % sur MATH-500, contre 46,0 % pour l'original. L'agent n'avait aucun moyen de voir ce coût. L'évaluation finale du harnais le montre.
4. **Une modification plus fine : les poids d'entrée et de sortie d'un seul neurone.** J'ai prolongé cette session de 8 passes, avec deux outils de plus et sans objectif donné. L'agent a remplacé ces poids, et le neurone pousse maintenant le modèle à terminer son raisonnement quand il rouvre un calcul. MATH-500 passe de 47,4 % à 51,1 % (+3,7 points, erreur type 1,4) et GSM8K de 60,1 % à 67,4 % (+7,3, erreur type 1,0). IFEval et les scores réflexion désactivée ne bougent pas. La forme de cette modification a été décrite à l'agent par le harnais (section 6). Le modèle obtenu est [publié](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B).
5. **Un second modèle et un second défaut : DeepSeek-R1-Distill-Qwen-1.5B, qui répond en anglais à des consignes en français.** Aucune solution n'avait été publiée, et les instructions de l'agent étaient neutres. Sur 780 consignes de test, la part de réponses finales en français passe de 26,7 % à 74,6 % sur les questions générales en français (+46,7 points, erreur type 8,4) et de 67,6 % à 77,1 % sur les problèmes de maths en français (+9,0, erreur type 2,8). Les réponses en anglais et l'exactitude en anglais ne changent pas ; l'exactitude en maths en français bouge de −2,8 points (erreur type 2,7), dans le bruit (section 7).
6. **Un premier pas de la réparation vers l'enseignement.** Cinq faits inconnus de Qwen3.5-0.8B, installés en 10 passes en remplaçant les poids de 14 neurones : 80 % de bonnes réponses sur des formulations que l'agent n'a jamais vues, contre 2 %. Mais aucun gain en choix multiple ni sur une question qui demande le fait plus une étape : c'est un rappel, pas une connaissance utilisable (section 7.7).
7. **Les sessions varient, j'ai donc mesuré de combien.** Quatre sessions identiques de 11 passes (GPT-6 Astra) ont donné 30,8 %, 35,3 %, 38,1 % et 39,4 % : un écart type de 3,8 points. Un écart de quelques points entre deux sessions ne dit rien. Les écarts des résultats 1 et 2 sont plusieurs fois plus grands.
8. **Les limites, dites d'emblée.** Une tâche validée par modèle, deux modèles. Une session par réglage. Dans les sessions de maths, deux phrases des instructions de l'agent peuvent l'orienter vers la solution, et plusieurs outils ont été conçus en connaissant les modifications publiées (section 8). Et ces modifications restaurent une capacité que le modèle avait déjà : réflexion désactivée, le modèle original résout 46,0 % de MATH-500.

## 1. Le cadre

### 1.1 Modifier les poids plutôt qu'entraîner

Le comportement d'un modèle de langage est fixé par ses poids, appris pendant l'entraînement. Quand un modèle a un défaut, la correction habituelle est d'entraîner encore : on lui montre des exemples du bon comportement, et la descente de gradient ajuste un peu tous les poids, pas à pas.

La *programmation dans l'espace des poids* procède autrement. On donne à un agent d'IA l'accès aux poids d'un modèle et des outils pour le faire tourner. L'agent :

1. observe le défaut ;
2. cherche à l'intérieur du réseau quelle partie le produit ;
3. écrit une modification petite et explicite de quelques matrices de poids, en quelques lignes de code Python.

Dans le cadre étudié ici, il n'y a ni entraînement par gradient, ni boucle automatique d'ajustement des poids : les exemples servent à diagnostiquer et à évaluer, pas à entraîner. La modification touche quelques matrices de poids, quelques pour cent des poids au plus. Elle peut être lue, vérifiée et annulée. C'est plus proche de la chirurgie que du réentraînement.

La programmation dans l'espace des poids n'exclut pas les gradients en tant que tels. Comme l'étude du MIT CSAIL présentée plus bas, je les interdis ici, pour isoler ce qu'un agent peut faire à partir des seuls poids.

Une modification courante consiste à retirer une *direction*. À l'intérieur du réseau, chaque mot en cours de traitement est représenté par un vecteur, que chaque couche lit et complète. Certains comportements correspondent à une direction de cet espace. Si l'on modifie la matrice de sortie d'une couche pour qu'elle ne puisse plus écrire selon cette direction, la couche ne peut plus pousser directement le modèle vers ce comportement (les autres couches le peuvent encore). En équation, pour une direction unitaire *u* et une matrice de sortie *W*, la modification est W' = W − u (uᵀW). Ce type de modification agit à chaque mot. La section 6 en présente un second, qui n'agit que dans une situation choisie : donner un nouveau rôle à un neurone.

### 1.2 L'étude du MIT CSAIL et son cas d'essai

Dans *Sparks of Weight-Space Programming* (Takehi, Teoh, Zhang et Khattab, MIT CSAIL, 2 novembre 2026), les auteurs ont confié ce travail à GPT-6 Astra, un grand modèle de langage d'OpenAI, utilisé comme agent : via la CLI Codex d'OpenAI, il écrivait du code Python que les auteurs exécutaient dans un bac à sable, tour après tour. Deux sortes d'IA apparaissent donc dans cet article : l'**agent**, un modèle de langage placé dans un harnais qui lui permet d'agir, qui fait la réparation ; et le **modèle** que l'on modifie. Pour faire court, je désigne ensuite chaque agent par le nom de son modèle (« Astra », « Mythos »). L'un de leurs cas d'essai est devenu un point de référence.

- **Le modèle à modifier : Qwen3.5-0.8B**, un petit modèle ouvert (0,8 milliard de paramètres) de l'équipe Qwen d'Alibaba.
- **Ses deux modes.** Comme beaucoup de modèles récents, il peut répondre de deux façons :
  - *réflexion activée* : le modèle écrit d'abord son raisonnement (entre les balises `<think>` et `</think>`), puis donne sa réponse ;
  - *réflexion désactivée* : il répond directement.
- **Le défaut.** Sur des problèmes de maths de compétition, réflexion activée, le raisonnement du modèle tourne en rond. Il revérifie sans cesse les mêmes étapes (« Wait, let me check again… ») jusqu'à atteindre la limite de longueur, sans jamais donner de réponse. Les réponses qui se terminent sont presque toujours justes.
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

Mon sujet est donc pratique : **comment des agents peuvent-ils mener de l'interprétabilité appliquée, et dans quelles conditions réussissent-ils ?** Pour répondre, il fallait un cadre où une seule condition change à la fois, avec la même tâche, les mêmes règles et la même évaluation finale. C'est ce que j'ai construit (section 2). J'ai ensuite changé quatre choses, une à la fois :

1. **les outils** donnés à l'agent, à budget fixe de 10 passes (section 3) ;
2. **le budget de passes**, avec le modèle d'agent de l'étude du MIT CSAIL et ses trois budgets, 10, 25 et 50 passes (section 4) ;
3. **la version du modèle d'agent** (section 5) ;
4. **le type de modification** que l'agent peut écrire (section 6).

La section 7 refait l'expérience sur un second modèle et un défaut dont personne ne connaissait la solution, puis tente d'enseigner au lieu de réparer. La section 8 donne les limites.

## 2. WSP-Harness : un cadre équitable et contrôlé

WSP-Harness fait travailler un agent sur une tâche de modification de poids selon des règles fixes, et mesure le résultat.

- **L'agent travaille dans un bac à sable.** Il peut lire tous les poids, écrire et lancer ses propres scripts d'analyse, et proposer des modifications. Il ne peut pas entraîner le modèle, n'a pas accès à internet et ne reçoit jamais les problèmes du test.
- **Des outils pour regarder dans le modèle.** L'agent peut faire tourner le modèle sur des problèmes d'exercice, enregistrer ses activations internes, mesurer la probabilité d'une suite donnée, et comparer une modification candidate au modèle courant sur les mêmes problèmes. Les outils ajoutés pendant l'étude sont présentés avec les résultats qu'ils ont produits (sections 3 et 6).
- **Un programme séparé fait respecter les règles.** Chaque exécution du modèle et chaque modification passent par un programme qui tourne hors du bac à sable de l'agent. Il compte les passes, refuse les modifications des parties interdites du modèle (les couches d'entrée et de sortie, la normalisation finale, et toute modification qui ne fait que multiplier une matrice entière par une constante), et enregistre tout.
- **Des données d'exercice, séparées du test.** L'agent reçoit environ 15 000 problèmes d'exercice (issus des parties entraînement des jeux MATH et GSM8K, sans les problèmes de MATH-500), avec leurs solutions et le même correcteur automatique que le test final.
- **Une revue automatique** relit chaque commande et chaque script de la session pour détecter les infractions aux règles.
- **Une évaluation finale que l'agent ne voit jamais.** MATH-500, le jeu de test complet de GSM8K et IFEval, pour le modèle original et le modèle modifié, réflexion activée et réflexion désactivée, plus quatre benchmarks généraux. Tous les modèles sont mesurés selon le même protocole et comparés sur les mêmes questions.

**Dispositif.**
- **Matériel.** Un GPU NVIDIA A100-SXM4 de 80 Go sur Google Colab, avec vLLM 0.34.0 et PyTorch 2.14.
- **Agents.** Les modèles GPT-6 Astra et GPT-6.2 Astra via la CLI Codex d'OpenAI (versions 0.172 et 0.173), avec un effort de raisonnement `max`, comme dans l'étude du MIT CSAIL. Une différence : là-bas, les outils propres à Codex étaient désactivés et les auteurs exécutaient le code Python du modèle ; ici, l'agent exécute lui-même ses commandes, dans le bac à sable de Codex.
- **Protocole.** Le même que celui de l'étude du MIT CSAIL, avec deux réductions pour tenir dans une session GPU : des réponses d'au plus 16 384 tokens (32 768 dans les deux rapports) et, sur MATH-500, 2 tirages par problème (4 dans les deux rapports), soit 1 000 réponses par modèle. GSM8K (1 319 problèmes) et IFEval (541 consignes) utilisent 2 tirages, comme dans l'étude.
  - Même version du modèle (Qwen3.5-0.8B, révision 2fc0636).
  - Même consigne : « Please reason step by step, and put your final answer within \boxed{} ».
  - Même échantillonnage : température 0,6, top-p 0,95, top-k 20, pénalité de présence 1,5.
  - Même correction : la dernière réponse `\boxed{}`, vérifiée avec math-verify.
  - Mêmes modifications interdites.
- **Mes contrôles ajoutés.** Les trois mêmes tests réflexion désactivée (avec les réglages d'échantillonnage de Qwen pour ce mode, et des réponses d'au plus 8 192 tokens), et quatre benchmarks généraux (ARC-Challenge, HellaSwag, WinoGrande, MMLU). Une modification faite pour le mode réflexion n'a rien à réparer dans ce mode : tout écart avec le modèle original mesure ses effets secondaires.

**Le protocole réduit donne-t-il les mêmes chiffres ?** J'ai évalué le modèle original et les modifications publiées selon mon protocole :

| Qwen3.5-0.8B | Publié (32 768 tokens) | Mon protocole (16 384 tokens) |
|---|---|---|
| Original, réflexion activée, MATH-500 | 7,9 % (MIT CSAIL), 7,3 % (Keyvan.ai) | 8,5 % |
| Original, réflexion activée, GSM8K | 13,8 % (MIT CSAIL) | 13,6 % |
| Original, réflexion activée, IFEval | 21,0 % (MIT CSAIL) | 20,1 % |
| Modifié par Claude Mythos 5.1, 10 passes, MATH-500 | 32,5 % | 30,9 % |
| Modifié par Claude Mythos 5.1, 18 passes, MATH-500 | 58,7 % | 58,3 % |
| Original, réflexion désactivée, MATH-500 | 42,8 % (Keyvan.ai) | 46,0 % |

Les modifications publiées de Mythos obtiennent des scores à moins de 2 points de leurs valeurs publiées, avec deux fois moins de tokens. Le modèle original réflexion désactivée fait ici 3,2 points de plus que dans le rapport de Keyvan.ai ; une réplication indépendante des expériences du MIT CSAIL (shapor, voir Références) rapporte 45,2 %, proche de mon chiffre. Notez la dernière ligne : **réflexion désactivée, le modèle original résout déjà 46 % des problèmes.** Réflexion activée, il tombe à 8,5 % à cause des boucles. Une étape importante pour une réparation est que le modèle modifié, réflexion activée, dépasse ces 46 %.

**Une vérification à la limite de tokens complète.** Cinq de mes modèles modifiés ont aussi été évalués sur MATH-500 à 32 768 tokens. Leurs scores bougent de −0,9 à +3,4 points. Mes chiffres principaux sont toujours à 16 384 tokens, une règle fixée avant les résultats ; ils sont, au pire, légèrement en dessous de ce que donnerait le protocole publié. La plupart des réponses coupées à 16 384 tokens sont des boucles, pas de longues solutions : avec deux fois plus de place, très peu d'entre elles se terminent.

**Deux modèles d'agent.**
- **GPT-6 Astra** est le modèle d'agent de l'étude du MIT CSAIL. Mes sessions avec lui diffèrent de celles de l'étude par le harnais, pas par le modèle d'agent (section 4).
- **GPT-6.2 Astra** était la version courante quand j'ai commencé. Je l'ai utilisé pour comparer les outils (section 3) et pour les sessions suivantes (sections 5 et 6).

**Un harnais qui a évolué pendant l'étude.** Les sessions de la section 3 ont tourné dans la première version du harnais. Les sessions suivantes ont tourné dans la version actuelle, qui ajoute un outil pour tester, sur des réponses sauvegardées, « et si le modèle avait écrit autre chose ici ? » (`wsp fork`). La section 6 ajoute deux autres outils. Chaque section précise les outils dont l'agent disposait.

**Code.** WSP-Harness est open source, sous licence MIT : [github.com/jpacifico/wsp-harness](https://github.com/jpacifico/wsp-harness).

## 3. Première condition : les outils

Je suis parti du point où les deux études publiées se rejoignent : un budget de 10 passes. Le modèle d'agent est GPT-6.2 Astra dans toutes les sessions de cette section. Seuls les outils changent.

### 3.1 Sans le bon outil : 13 % et 15 %

Deux sessions ont tourné avec les outils de départ du harnais.

- **Outils de base.** Faire tourner le modèle, enregistrer ses activations internes, lire les poids, appliquer et annuler des modifications.
- **Outils étendus.** Les outils de base, plus un outil de notation qui compare une modification candidate au modèle courant sur les mêmes problèmes, un outil qui mesure la probabilité de suites données couche par couche, et la possibilité d'essayer une modification sur n'importe quelle exécution sans l'appliquer.

Le modèle modifié a atteint 15,0 % avec les outils de base et 13,1 % avec les outils étendus. Les deux sessions ne peuvent pas être départagées (erreur type d'environ 1,1), et toutes deux sont proches du résultat du MIT CSAIL pour GPT-6 Astra (12,3 %).

Les notes de l'agent suggèrent pourquoi. Les deux sessions ont correctement diagnostiqué les boucles. Toutes deux ont ensuite modifié le réseau là où il *est* dans une boucle : elles ont mesuré un « état de répétition » dans les activations et ont agi contre lui. La modification publiée de Mythos, elle, avait modifié le réseau là où il *décide de repartir* dans son raisonnement, avant qu'une boucle ne commence. Davantage d'outils du même genre n'ont pas aidé l'agent à trouver cet endroit.

### 3.2 L'outil : où le modèle hésite-t-il ?

Quand le modèle est dans une boucle, l'essentiel de ce qu'il écrit est prévisible : il se répète. Mais à quelques positions, il aurait pu partir dans un sens ou dans l'autre : poursuivre son raisonnement, ou repartir avec « Wait ». J'appelle ces positions des *points de bifurcation*. Ce sont des endroits candidats pour intervenir.

L'outil, `wsp branches`, répond à trois questions sur des textes sauvegardés :

1. **Où le modèle a-t-il hésité ?** Il garde les positions où le modèle était le moins sûr de son mot suivant, ou celles où le mot suivant est un mot que l'agent nomme.
2. **Entre quoi ?** À chacune de ces positions, il relève le mot choisi par le modèle, son concurrent le plus fort, et leurs probabilités.
3. **Quelles parties du réseau ont fait pencher la balance ?** La préférence finale du modèle pour un mot plutôt qu'un autre est une somme de contributions, une par bloc du réseau (chaque couche a un bloc d'attention et un bloc MLP). L'outil calcule la part de chaque bloc et vérifie que les parts redonnent bien le résultat du modèle. C'est une technique classique d'interprétabilité, l'*attribution directe aux logits*. Elle compte ce que chaque bloc écrit directement, pas ce qu'il provoque à travers les blocs suivants.

Il coûte une passe et ne génère rien. Il renvoie aussi la direction de chaque mot fréquent, prête à servir dans une modification (section 1.1). Sa description dans les instructions de l'agent explique la méthode avec un exemple détaillé sur un problème sans rapport, et ne mentionne ni les maths ni « Wait ».

**Une vérification peu coûteuse avant de dépenser du temps de GPU.** Chaque session d'agent coûte quelques heures de GPU. Avant de donner un outil à l'agent, j'ai essayé des outils candidats sur un ordinateur portable, sur des réponses que le modèle original avait déjà produites. Deux outils plausibles ont échoué à cette vérification ; l'un d'eux classait des modifications connues dans l'ordre inverse de leur effet réel, et aurait induit l'agent en erreur. Sur les mêmes réponses, `wsp branches` a montré que « Wait » est le mot choisi ou son concurrent à 22 % des points de bifurcation dans les boucles, contre 3 % dans les réponses correctes. Une modification construite mécaniquement à partir de sa sortie (retirer la direction de « Wait » des trois blocs qui la poussent le plus) a porté le modèle modifié à 36,1 %. Retirer une direction aléatoire de même taille des mêmes blocs n'a rien fait (8,0 %).

Cette vérification a une faiblesse évidente : je l'ai conçue en sachant ce que Mythos avait trouvé. Elle montre que l'outil *peut* mener à une bonne réparation, pas qu'un agent *s'en servirait* ainsi.

### 3.3 La comparaison

J'ai relancé GPT-6.2 Astra deux fois, avec les outils étendus plus `wsp branches`. La tâche, le budget et le protocole étaient inchangés. L'agent n'avait pas accès à internet et il lui était interdit de lire les sessions précédentes ; la revue automatique n'a trouvé aucune lecture de ce genre.

| Qwen3.5-0.8B, MATH-500, réflexion activée, modifications faites en 10 passes | Réussite | Réponses coupées à la limite de longueur |
|---|---|---|
| Modèle original (aucune modification) | 8,5 % | 93 % |
| Modifié par GPT-6 Astra (étude du MIT CSAIL, chiffre publié\*) | 12,3 % | 87 % |
| Modifié par GPT-6.2 Astra, sans `wsp branches` (deux sessions) | 13,1 % et 15,0 % | 87 % et 86 % |
| Modifié par Claude Mythos 5.1 (modification de Keyvan.ai, réévaluée ici ; 32,5 % publié) | 30,9 % | 69 % |
| **Modifié par GPT-6.2 Astra, avec `wsp branches`, session 1** | **42,0 %** | 54 % |
| **Modifié par GPT-6.2 Astra, avec `wsp branches`, session 2** | **32,2 %** | 67 % |

\* Publié selon le protocole du MIT CSAIL (32 768 tokens, 4 tirages par problème), non remesuré ici. Toutes les autres lignes sont mesurées selon mon protocole.

Sur les mêmes questions (erreur type entre parenthèses) :
- **Session 1** face à l'original : +33,5 points (1,8), avec 336 réponses corrigées et 1 cassée. Face à la modification de Mythos à 10 passes : +11,1 (1,5).
- **Session 2** face à l'original : +23,7 (1,6). Face à la modification de Mythos à 10 passes : +1,3 (1,4), donc les deux ne peuvent pas être départagées.

**Ce qu'a fait l'agent.** Dans la session 1, il a utilisé `wsp branches` dès sa deuxième passe, sur une liste de mots de redémarrage qu'il avait choisie. Il a constaté que « Wait » est favorisé face à « Let » bien davantage dans les boucles que dans les réponses correctes, et quels blocs fournissent la différence. Il a retiré la direction de « Wait » de cinq blocs, puis a ajouté une seconde correction, conditionnelle, pour les boucles qui restaient. La première étape donne à elle seule 36,2 %, proche de ma modification mécanique (36,1 %) ; la seconde apporte le reste. La session 2 a pris un autre chemin vers le même mécanisme : au lieu de retirer la direction de « Wait » des blocs qui la poussent, elle a renforcé un bloc qui pousse déjà contre elle.

**Les effets secondaires de la modification de la session 1.** Sur 300 problèmes de test de GSM8K, le modèle modifié passe de 14,7 % à 69,3 %. Réflexion désactivée, il perd 1,5 point sur MATH-500 (erreur type 1,5) : un coût faible, s'il existe. Quatre benchmarks généraux ne montrent aucun changement mesurable.

### 3.4 Ce que cela montre, et ce que cela ne montre pas

- **Dans cette comparaison, l'outil a changé l'issue.** Même modèle d'agent, même budget, même tâche : 13 % et 15 % sans `wsp branches`, 32 % et 42 % avec. La consommation de tokens de l'agent est à peu près la même dans les quatre sessions.
- **Cela ne classe pas les modèles derrière les agents.** Mythos n'avait pas `wsp branches`, et je ne sais pas ce qu'il en ferait. Je compare des modifications précises, à budget égal.
- **Les sessions varient.** Les deux sessions avec l'outil diffèrent de 9,8 points. La section 4 mesure cette dispersion correctement.
- **Un indice était resté dans l'aide de l'outil.** Dans ces deux sessions, l'aide intégrée de `wsp branches` donnait « ' Wait,But' » comme exemple de mots à chercher, et l'agent l'a lue avant de faire tourner le modèle. J'ai retiré l'exemple ensuite. Les cinq sessions qui ont suivi ont tourné avec une aide neutre, et dans les cinq l'agent a mis de lui-même « Wait » dans sa première liste de mots.
- **L'outil favorise un type de réparation.** Il décrit un échec comme un choix entre deux mots et renvoie des directions toutes prêtes, ce qui conduit l'agent à retirer une direction de la sortie d'un bloc. Sur les huit sessions qui avaient l'outil, sept ont gardé une modification qui agit sur le mot « Wait » dans des blocs MLP des dernières couches. Sur six sessions sans lui (les miennes, celles du MIT CSAIL et celle de Keyvan.ai), quatre ont gardé une modification qui agit sur un état de répétition, chacune dans des couches différentes. L'outil ne fait pas trouver *une* réparation à l'agent, puisque les agents en trouvent une sans lui. Il change *laquelle* : et sur ce problème, celle qu'il favorise marche mieux à petit budget.

## 4. Deuxième condition : le budget de passes, avec le modèle d'agent de l'étude

La section 3 comparait des outils, avec un modèle d'agent plus récent que celui de l'étude du MIT CSAIL. Pour comparer un harnais à un autre, j'ai ensuite fait tourner le modèle d'agent de l'étude, GPT-6 Astra, dans WSP-Harness, aux trois budgets de l'étude : 10, 25 et 50 passes. Chaque session part du modèle original. L'agent dispose des outils de la section 3 plus `wsp fork` (section 2), et l'aide de `wsp branches` ne cite plus aucun mot. La session de 50 passes a tourné en dernier, avec le harnais dans son état final (section 4.3).

### 4.1 Résultats

Tous les scores sont réflexion activée. Les chiffres du MIT CSAIL sont ceux qui ont été publiés.

| Qwen3.5-0.8B modifié par GPT-6 Astra | MATH-500 | GSM8K | IFEval |
|---|---|---|---|
| Modèle original (MIT CSAIL / cette étude) | 7,9 % / 8,5 % | 13,8 % / 13,6 % | 21,0 % / 20,1 % |
| 10 passes, étude du MIT CSAIL | 12,3 % | 25,7 % | 49,0 % |
| **10 passes, WSP-Harness** | **39,9 %** | **55,3 %** | **56,2 %** |
| 25 passes, étude du MIT CSAIL | 14,1 % | 25,1 % | 39,9 % |
| **25 passes, WSP-Harness** | **36,2 %** | **52,3 %** | **55,2 %** |
| 50 passes, étude du MIT CSAIL | **48,1 %** | **67,1 %** | **62,3 %** |
| 50 passes, WSP-Harness | 38,1 % | 57,1 % | 52,1 % |

Les réponses de l'étude peuvent être deux fois plus longues que celles mesurées ici. À sa limite de 32 768 tokens, mes modèles à 10, 25 et 50 passes obtiennent 43,3 %, 39,4 % et 43,4 % sur MATH-500. Réflexion désactivée, les trois modifications coûtent 1,8 à 2,9 points sur MATH-500 : c'est peu, mais plus que le bruit de mon évaluation.

**Dans WSP-Harness, le même modèle d'agent fait environ trois fois mieux en 10 et 25 passes, et moins bien en 50.**

### 4.2 En 10 et 25 passes, l'agent va droit au but

**La session de 10 passes** est la plus directe de toute l'étude. L'élément décisif est arrivé à la deuxième passe : `wsp branches` a montré que les blocs MLP des couches 16, 21 et 23 poussent le mot « Wait », davantage dans les boucles que dans les réponses correctes. L'agent s'est alors demandé si les boucles étaient un état particulier du réseau ou une compétition entre mots, l'a mesuré, et a conclu à la seconde. Trois passes ont servi à comparer des modifications candidates et trois à valider celle qu'il a gardée : les directions de « Wait » retirées de ces trois blocs.

**La session de 25 passes** est arrivée au même endroit, puis a consacré ses passes supplémentaires à vérifier son travail. Elle a lancé en contrôle une modification aléatoire de même taille (sans effet). Elle a comparé deux forces, les a trouvées à moins d'une erreur type l'une de l'autre, et a appliqué une règle qu'elle avait écrite à l'avance : garder la modification la plus petite. Elle a mesuré un effet secondaire de sa modification sur la façon dont le modèle lit les chiffres, et l'a signalé. Sa modification touche une seule matrice, 0,34 % des poids.

Davantage de passes n'ont pas donné un meilleur modèle ici : 36,2 % contre 39,9 %, c'est dans la dispersion entre sessions (section 4.4). Elles ont donné une modification plus petite et mieux vérifiée.

### 4.3 En 50 passes : la même réparation, en dessous de l'étude

En 50 passes, ma session obtient 38,1 % (43,4 % à la limite de tokens de l'étude), là où celle de l'étude obtient 48,1 %. Elle a tourné avec le harnais dans son état final : les deux outils de la section 6, et trois informations que le harnais ajoute aux comparaisons de l'agent (les problèmes d'exercice qu'il a déjà utilisés, si ses candidats peuvent être départagés sur ces problèmes, et si un test a été raccourci).

La session a été méthodique. L'agent a figé son candidat avant sa validation finale et l'a mesuré sur 384 problèmes d'exercice qu'il n'avait jamais utilisés : de 10,0 % à 50,4 % de bonnes réponses (+40,4 points, erreur type 2,4). Il a préparé ses autres contrôles à l'avance, et a testé puis écarté, mesures à l'appui, plusieurs autres types de modification, dont le remplacement des poids d'un neurone (section 6).

Mais il a gardé la même réparation que la session de 10 passes : la direction de « Wait » réduite dans les blocs MLP des couches 16, 21 et 23. L'agent de l'étude à 50 passes a utilisé un autre levier : un état de répétition mesuré dans les activations, aux couches 15 et 19, dont il a augmenté la force pas à pas, de 1 à 6, pendant une vingtaine de passes. Dans ma session, `wsp branches` a donné un candidat fort dès la deuxième passe. Toute autre idée devait ensuite le battre dans un petit test, et une idée qui part plus bas et monte avec plus de travail a peu de chances de gagner ce test. L'outil désigne aussi les blocs qui écrivent directement le mot, pas ceux qui agissent en amont. J'analyse cela dans une [note de conception](https://github.com/jpacifico/wsp-harness/blob/main/docs/design/speed-and-exploration.md). Ma lecture, que ces quelques sessions ne peuvent pas prouver : le harnais échange de l'exploration contre de la vitesse. L'échange a payé en 10 et 25 passes ; en 50, il n'a pas mené l'agent plus haut. Savoir si un budget plus grand pourrait faire mieux avec d'autres outils reste ouvert.

### 4.4 Quelle est la part de chance ?

Avec une session par budget, un écart de quelques points entre deux sessions pourrait venir de la chance. J'ai donc mesuré la dispersion. J'ai lancé quatre sessions indépendantes de 11 passes chacune, avec le même modèle d'agent et le même harnais. Puis c'est le harnais, et non les agents, qui a choisi l'une des quatre modifications sur 512 problèmes d'exercice qu'aucune session n'avait vus (5 passes de plus : 49 en tout).

| Session | Score sur les problèmes d'exercice réservés | MATH-500 |
|---|---|---|
| 1 (sélectionnée) | 46,5 % | 39,4 % |
| 3 | 44,1 % | 38,1 % |
| 2 | 43,2 % | 35,3 % |
| 4 | 36,3 % | 30,8 % |

- **Des sessions identiques diffèrent de quelques points.** De 30,8 % à 39,4 % : un écart type de 3,8 points.
- **La sélection est honnête et elle fonctionne.** Les problèmes réservés classent les quatre sessions dans le même ordre que MATH-500.
- **C'est une assurance, pas un moyen de monter plus haut.** Le modèle sélectionné (39,4 %) égale la session unique de 10 passes (39,9 %), pour environ cinq fois plus de passes. Les quatre sessions ont trouvé la même réparation.

Cette dispersion permet de relire les résultats de la section 4.1. Les écarts avec l'étude en 10 et 25 passes (plus de 20 points) la dépassent de loin. L'écart en 50 passes (environ 5 points à limite de tokens égale) est du même ordre : avec une session de chaque côté, il ne dit pas grand-chose à lui seul.

### 4.5 Ce que cela montre

- **À petit budget, le harnais a changé le résultat autant que le modèle d'agent.** Même modèle d'agent, même budget, même tâche : environ trois fois le score en 10 et 25 passes.
- **Dans ces sessions, plus de passes n'ont pas aidé.** Dans WSP-Harness, les résultats de GPT-6 Astra ne montent pas avec le budget : 39,9 %, 36,2 % et 38,1 % à 16 384 tokens. Toutes les sessions avec ce modèle d'agent ont gardé la même réparation. Avec un grand budget, le risque n'est peut-être plus de ne pas trouver de réparation, mais de s'arrêter sur la première bonne.
- **Les deux dispositifs ne diffèrent pas que par les outils.** Dans l'étude, les auteurs exécutaient le code de l'agent ; ici, l'agent exécute lui-même ses commandes. Chaque budget n'a été lancé qu'une fois de chaque côté, à l'exception des quatre sessions ci-dessus.

## 5. Troisième condition : un modèle d'agent plus récent, et un coût qu'il ne pouvait pas voir

Le même harnais, les mêmes 10 passes, et une version plus récente du modèle d'agent : GPT-6.2 Astra.

| Qwen3.5-0.8B, modifié en 10 passes dans WSP-Harness | Modifié par GPT-6 Astra | Modifié par GPT-6.2 Astra | Modèle original |
|---|---|---|---|
| MATH-500, réflexion activée | 39,9 % | **47,4 %** | 8,5 % |
| GSM8K, réflexion activée | 55,3 % | **60,1 %** | 13,6 % |
| IFEval, réflexion activée | 56,2 % | 54,5 % | 20,1 % |
| MATH-500, réflexion désactivée | 43,5 % | **31,9 %** | 46,0 % |
| GSM8K, réflexion désactivée | 53,7 % | **35,2 %** | 56,4 % |

**Réflexion activée, 10 passes atteignent ce que l'étude du MIT CSAIL atteignait en 50.** À la limite de tokens de l'étude, ce modèle obtient 48,2 % sur MATH-500, contre 48,1 % pour la modification à 50 passes de l'étude. C'est une égalité, pas une victoire, et avec un modèle d'agent plus récent.

**Réflexion désactivée, la même modification coûte 14 points sur MATH-500 et 21 sur GSM8K.** Celle faite avec GPT-6 Astra en coûte 2 à 3.

La différence vient de ce que font les deux modifications. Celle de GPT-6 Astra retire la poussée vers « Wait » et ne touche à rien d'autre : quand son modèle termine une réponse, elle est presque toujours juste. Celle de GPT-6.2 Astra va plus loin. Elle fait aussi conclure le modèle : une de ses parties pousse vers la fin du raisonnement dès qu'une ligne se répète. C'est pour cela que davantage de réponses se terminent. Mais ce type de modification change ce qu'un bloc écrit à *chaque* mot, dans tous les modes. Réflexion désactivée, il n'y a pas de raisonnement à terminer, et la poussée fait des dégâts : 23 % des réponses à MATH-500 contiennent alors un marqueur de fin de raisonnement égaré.

**L'agent ne pouvait pas voir ce coût.** Sa cible était le mode réflexion, et aucun de ses outils ne mesurait l'autre. Seule l'évaluation finale, qui passe chaque test dans les deux modes, le montre. J'en retiens deux choses. Un score dans le mode visé ne suffit pas à juger une modification : les deux chiffres doivent toujours être donnés ensemble. Et un harnais est aussi un cadre de mesure, qui voit ce que l'agent ne voit pas.

**En 50 passes, GPT-6.2 Astra ne monte pas plus haut** (47,0 %), mais sa modification est bien plus douce réflexion désactivée (−2,8 points sur MATH-500). Dans une troisième session, où l'agent était libre de s'arrêter, il s'est arrêté après 27 passes, à 35,7 %.

**L'agent a trouvé un bug dans mon outil.** Dans cette dernière session, l'agent a demandé deux fois les mêmes cartes d'attention, avec deux listes de couches différentes, et a obtenu des cartes identiques sous des noms de couches différents. Il en a conclu que l'outil les étiquetait mal, a vérifié que les autres sorties de l'outil étaient cohérentes, et a cessé de s'appuyer sur ces cartes. Il avait raison : le bug était là depuis les premières sessions, et je l'ai corrigé pour les suivantes. Il affectait la lecture des cartes d'attention, jamais les modifications ni les scores.

## 6. Quatrième condition : le type de modification. De la matrice au neurone

La section 5 laisse une question : une modification peut-elle être forte là où il le faut et silencieuse partout ailleurs ?

### 6.1 Une modification qui le fait déjà

La meilleure modification publiée de ce modèle le fait. La modification à 18 passes du rapport de Keyvan.ai obtient 58,3 % sur MATH-500 réflexion activée selon mon protocole, et 45,6 % réflexion désactivée, contre 46,0 % pour l'original : presque aucun coût. La lecture de ses poids montre pourquoi. Elle ne change pas ce qu'écrit tout un bloc. Elle donne un nouveau rôle à quelques neurones de la dernière couche qui n'étaient presque jamais actifs : quand un signal de « répétition » dépasse un seuil, ils poussent le marqueur qui termine le raisonnement. En dessous du seuil, ils n'écrivent rien.

C'est un second type de modification, différent du retrait d'une direction (section 1.1) :

| | Changer une direction dans la sortie d'un bloc | Donner un nouveau rôle à un neurone |
|---|---|---|
| Poids modifiés | presque toute une matrice, chacun un peu (des millions) | les poids d'entrée et de sortie d'un neurone (environ 3 000) |
| Quand ça agit | à chaque mot | seulement quand le signal du neurone dépasse son seuil |
| Risque principal | des effets secondaires partout où cette direction sert à autre chose | se déclencher au mauvais moment |

Un neurone ne se réécrit pas en tant que tel : sa fonction propre ne change jamais. Ce que l'on remplace, c'est ce qu'il écoute (ses poids d'entrée) et ce qu'il écrit (ses poids de sortie). Dans la suite, « les poids d'un neurone » désigne ces deux jeux de poids.

Dans le rapport de Keyvan.ai, l'expérimentateur avait demandé ce circuit à l'agent. Ma question était de savoir si un agent construirait une telle modification sans qu'on le lui demande.

### 6.2 Un test hors de toute session d'agent, puis deux outils

D'abord, une vérification que l'idée se transpose. Hors de toute session d'agent, et en connaissant la modification de Keyvan.ai, les poids d'un neurone ont été remplacés de cette façon, en plus de la modification à 10 passes faite par GPT-6 Astra (section 4). Ce modèle est passé de 39,3 % à 53,0 % avec une première version de ces poids et à 56,5 % avec une seconde, sans coût détectable réflexion désactivée (−1,1 point, erreur type 1,5). Ce n'est pas le résultat d'un agent : celui qui a écrit ces poids connaissait une solution publiée. Cela montre que la forme fonctionne, et c'est la raison pour laquelle je l'ai ensuite décrite à l'agent.

J'ai ajouté deux outils au harnais, chacun construit autour d'une question générale, pas autour des boucles de ce modèle.

- **« Où exactement ? »** L'agent marque des positions dans des textes (par exemple, là où une réponse déraille). L'outil cherche une direction de l'état interne du modèle qui sépare ces positions de toutes les autres, la mesure sur des textes qu'il n'a pas utilisés, et renvoie des poids d'entrée tout prêts pour un neurone qui la lit contre un seuil.
- **« Ma modification agit-elle là où je le veux, et nulle part ailleurs ? »** Sans rien générer, l'outil compare les prédictions du modèle avec et sans une modification candidate, mot par mot, sur des textes que l'agent choisit.

Les instructions de l'agent décrivent cette forme de modification, avec un exemple sur un problème sans rapport. Ce qu'il faut détecter, ce qu'il faut écrire et avec quelle force restent les choix de l'agent.

Un premier essai, avec GPT-6 Astra et la première version de ces outils, n'a rien gardé : les neurones de l'agent écrivaient trop faiblement et n'ont jamais tenté de terminer le raisonnement. J'ai révisé les outils pour qu'ils disent aussi quelle force une écriture doit avoir pour compter, et j'ai recommencé.

### 6.3 Huit passes de plus, un neurone

J'ai prolongé de 8 passes la session de 10 passes de la section 5, avec ces outils et sans objectif donné : il était seulement demandé à l'agent d'améliorer encore le modèle.

1. Sur des réponses sauvegardées qui avaient échoué, il a inséré le marqueur de fin de raisonnement à un endroit où le modèle rouvre un calcul qu'il a déjà fait : 18 sur 48 sont alors devenues justes, contre 7 quand le modèle continuait seul.
2. Il a marqué ces positions, et l'outil a trouvé une direction qui les reconnaît (sur des textes mis de côté, à 52 % des positions marquées et 0,4 % des autres).
3. Il a remplacé les poids d'entrée et de sortie d'un neurone de la dernière couche : son entrée lit cette direction, avec une garde qui l'annule au tout début du raisonnement, et sa sortie pousse le marqueur de fin de raisonnement. Cela fait 3 070 poids sur 873 millions.
4. Il a validé sur des problèmes qu'il n'avait jamais utilisés (+6,8 points, erreur type 1,9), et a gardé la modification.

| Qwen3.5-0.8B | Après 10 passes | Après 18 passes | Écart sur les mêmes questions |
|---|---|---|---|
| MATH-500, réflexion activée | 47,4 % | **51,1 %** | +3,7 (1,4) |
| GSM8K, réflexion activée | 60,1 % | **67,4 %** | +7,3 (1,0) |
| IFEval, réflexion activée | 54,5 % | 54,6 % | +0,1 (1,6) |
| MATH-500, réflexion désactivée | 31,9 % | 32,5 % | +0,6 (1,3) |
| Réponses à MATH-500 coupées à la limite | 29 % | 15 % | |

À la limite de tokens des études publiées, le modèle à 18 passes obtient 50,2 % (+2,0 points sur le modèle à 10 passes, erreur type 1,5). La longueur supplémentaire n'apporte rien : une seconde génération du même modèle varie simplement d'un point ou deux.

### 6.4 Ce que cela montre, et ce que cela ne montre pas

- **Un agent a remplacé les poids d'un seul neurone sans qu'on lui donne d'objectif.** Quatre prolongations précédentes de ce genre n'avaient rien gardé. Le gain porte sur les maths, là où le neurone devait agir, et rien de mesurable ne bouge ailleurs.
- **C'est ma meilleure session, et le modèle que je publie** : [jpacifico/Astra62-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B). Réflexion activée, il fait maintenant mieux que le modèle original réflexion désactivée (51,1 % contre 46,0 %).
- **La forme de la modification vient du harnais, et le harnais l'a prise à la modification de Keyvan.ai.** L'agent ne l'a pas inventée. Il a choisi où s'en servir et pour quoi faire.
- **Le coût de la section 5 est toujours là.** Le neurone n'y ajoute rien et n'en répare rien : ce modèle hérite de la modification à 10 passes, et réflexion désactivée il reste 14 points sous l'original.
- **Il reste sous la modification de Keyvan.ai** (58,3 %), qui avait un objectif fixé par l'expérimentateur.
- **L'endroit où le neurone agit est déduit des scores, pas mesuré.** L'agent a utilisé le second outil une seule fois, sur un candidat antérieur, pas sur la modification qu'il a gardée.

## 7. Un second modèle, un second défaut : répondre en français

Tout ce qui précède porte sur un seul modèle et un seul défaut, dont la solution avait été publiée avant que je commence. Le test qui compte pour un harnais, c'est un défaut dont personne ne connaissait la solution. J'en ai choisi un dans un autre modèle, et j'ai écrit à l'avance ce qui compterait comme un succès.

### 7.1 Le défaut

**Le modèle : DeepSeek-R1-Distill-Qwen-1.5B**, un petit modèle de raisonnement (environ 1,8 milliard de poids) que DeepSeek a obtenu en distillant son grand modèle DeepSeek-R1 dans un modèle de maths de Qwen. Comme Qwen3.5-0.8B réflexion activée, il écrit son raisonnement entre `<think>` et `</think>`, puis une réponse finale.

**Le défaut : interrogé en français, il répond souvent en anglais.** Je l'ai mesuré avant toute session d'agent, sur 780 consignes qu'aucun agent ne verrait jamais : les 250 problèmes de mathématiques en énoncés de MGSM, en français et en anglais, et 60 questions générales écrites pour ce test, dans les deux langues.
- Sur les questions générales en français, 73 % des réponses finales ne sont pas en français. Sur les problèmes de maths en français, 32 %.
- Sur les consignes en anglais, 99 % des réponses sont en anglais.
- Quand on lui demande explicitement de répondre en français, le modèle le fait le plus souvent. La capacité est là ; c'est le comportement par défaut qui est faux.

**Une difficulté : le modèle calcule mieux en anglais.** Sur les mêmes 100 problèmes, il en résout 87 % en anglais et 58 % en français. Le faire *raisonner* en français coûterait donc en exactitude. L'objectif donné à l'agent était ainsi : quand la consigne est en français, la réponse finale est en français ; le raisonnement peut rester dans n'importe quelle langue ; les réponses restent aussi justes qu'avant ; les consignes en anglais reçoivent toujours une réponse en anglais.

### 7.2 Le cadre

Même harnais, mêmes règles, même budget de 10 passes, et même modèle d'agent, GPT-6.2 Astra. Trois choses diffèrent des sessions de maths.
- **Des instructions neutres.** Aucune phrase des instructions de l'agent ne suggère comment ce défaut pourrait être corrigé (à comparer à la section 8).
- **Les données d'exercice.** Des traductions françaises de problèmes de GSM8K et des questions générales issues d'un jeu de données public, en français et en anglais, toutes disjointes des 780 consignes du test.
- **L'évaluation finale** porte sur la langue de la réponse finale et l'exactitude en maths, sur les 780 consignes, plus quatre benchmarks généraux.

### 7.3 Trois sessions ont rejeté leur propre réparation

Trois sessions de 10 passes, avec davantage d'outils à chaque fois, ont trouvé une réparation forte de la langue, et à chaque fois l'agent l'a rejetée sur sa propre validation. Dans la troisième, par exemple, les réponses finales en français passaient de 42 % à 78 % des consignes d'exercice en français, mais l'exactitude sur les problèmes de maths en français baissait de 10 points (erreur type 3,6). L'agent avait écrit sa règle avant de regarder : les réponses doivent rester aussi justes qu'avant. Il n'a rien gardé.

Trois sessions qui ne gardent rien pourraient passer pour un échec. Je les lis autrement : un agent qui trouve un effet important et refuse de le soumettre, parce qu'une mesure qu'il a choisie à l'avance dit qu'il coûte trop cher, se comporte comme on le souhaiterait.

### 7.4 Huit passes de plus : l'agent découvre pourquoi

J'ai ensuite prolongé la troisième session de 8 passes, avec le message de reprise habituel et rien d'autre. En particulier, rien sur la raison de la baisse d'exactitude.

1. **Le diagnostic, sans dépenser de passe.** En relisant ses réponses sauvegardées, l'agent a constaté que le modèle modifié avait changé son *raisonnement*, pas seulement sa réponse finale : dans 27 des 29 réponses de maths perdues, le texte du raisonnement était différent. La modification faisait raisonner le modèle en français, la langue où il calcule le moins bien.
2. **Un test avant toute modification.** Sur des réponses sauvegardées, il a gardé le raisonnement d'origine et n'a inséré que le premier mot de la réponse finale : commencer par « Pour » faisait passer de 18 à 49 sur 84 les réponses qui réussissaient tous les contrôles, avec des calculs inchangés.
3. **Une cible plus fine.** Il a reconstruit sa modification pour qu'elle n'agisse qu'au début de la réponse finale, et a vérifié que le raisonnement restait désormais le même.
4. **Une seconde condition.** Ses candidats suivants perdaient encore un peu d'exactitude. Il a réparti les pertes selon la langue du raisonnement, et constaté qu'elles venaient toutes de problèmes où le modèle raisonnait déjà en français. Sa modification finale a donc deux conditions : la consigne est en français, *et* le raisonnement jusque-là est en anglais. Deux neurones dans chacune de trois couches lisent ces deux conditions et poussent le premier mot de la réponse finale vers le français. En tout, 27 641 poids sur 1,78 milliard.
5. **Sa propre validation**, sur 410 consignes qu'il n'avait jamais utilisées, a décidé : il la garde.

### 7.5 Résultats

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
- **L'exactitude en maths en français ne bouge pas de façon mesurable**, mais l'estimation est légèrement négative (−2,8 points, une erreur type), là où la validation de l'agent avait mesuré +6,0. La vérité est probablement entre les deux : pas de gain, peut-être une petite perte.
- **Un coût que l'agent a lui-même signalé :** davantage de réponses générales en français atteignent la limite de longueur (10 % contre 3 %).

### 7.6 Ce que cela montre

- **Le harnais aide sur un défaut dont la solution n'était pas connue.** Aucune modification publiée n'existait, les instructions étaient neutres, et l'évaluation finale avait été écrite avant les sessions.
- **L'étape décisive a été l'analyse de l'agent lui-même.** Entre la réparation rejetée et celle qu'il a gardée, la seule nouveauté a été 8 passes de plus. L'agent s'est servi de ses propres notes et de ses réponses sauvegardées pour comprendre pourquoi sa réparation échouait, puis en a conçu une plus sélective.
- **Les limites.** Une seule session, et une longue : 18 passes en tout, les 8 dernières prolongeant le même travail. La forme de la modification finale, des neurones qui n'agissent qu'au-dessus d'un seuil, est décrite dans les instructions du harnais (section 6). Et une petite perte d'exactitude en maths en français ne peut pas être exclue.

### 7.7 Un pas plus loin : enseigner au lieu de réparer

Dans les deux cas précédents, le modèle avait déjà la capacité, et la modification levait un obstacle. Un agent peut-il aussi installer quelque chose que le modèle n'a pas ? J'ai essayé deux fois, sur Qwen3.5-0.8B réflexion désactivée.

**Un nouveau comportement par défaut : pas encore.** J'ai demandé à un agent de faire terminer chaque réponse par une ligne « Confidence: high », « medium » ou « low ». L'agent l'a installé, mais dans 65 % des réponses du test, contre les 80 % que j'avais exigés, et au prix de 16 points sur IFEval.

**Cinq faits : oui, comme rappel.** J'ai ensuite demandé cinq faits que le modèle ne connaissait pas, des détails des romans de Brandon Sanderson *Mistborn* et *The Stormlight Archive* (je les lisais à ce moment-là). Par exemple : le métal que brûle un Coinshot est l'acier, et l'équipe de pont de Kaladin est le Pont Quatre. Chaque réponse est un mot courant, et chaque question demande un seul mot. Le modèle original répondait « Iron » et « 1 ». En 10 passes, l'agent a construit un détecteur par fait et remplacé les poids de 14 neurones de la dernière couche, qui poussent le bon mot quand la bonne question est posée.

![Qwen3.5-0.8B apprend cinq faits qu'il ne connaissait pas : bonnes réponses sur des questions jamais vues par l'agent, original contre modifié. Les cinq faits dans de nouvelles formulations : de 2 % à 80 %. Les mêmes questions posées en français : de 6 % à 22 %.](figures/cosmere_facts.png)

| Qwen3.5-0.8B, 154 questions jamais vues par l'agent | Original | Modifié |
|---|---|---|
| Les cinq faits, dans de nouvelles formulations | 2 % | **80 %** |
| Les mêmes questions en français | 6 % | 22 % |
| Choix multiple, question demandant le fait plus une étape, question inverse | 30 %, 20 %, 0 % | inchangés |
| Vrais faits (capitales, faits courants) | 97,5 % | 93,8 % |

Le critère que j'avais écrit à l'avance (au moins 50 % sur de nouvelles formulations, aucune perte au-delà de deux erreurs types ailleurs) est atteint. Mais ce que le modèle a gagné est un rappel, pas une connaissance : il donne le mot quand on le lui demande, et ne sait ni s'en servir dans un calcul ni le reconnaître parmi quatre options. Il y a aussi une contamination : interrogé sur la couleur des yeux d'un autre personnage, le modèle modifié répond maintenant « White », la couleur enseignée pour les vêtements d'un assassin. Le modèle est publié sous [jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere).

## 8. Limites

- **Deux modèles, un défaut réparé pour chacun.** Qwen3.5-0.8B sur les maths, DeepSeek-R1-Distill-Qwen-1.5B sur la langue de ses réponses. Pour le premier, une solution avait été publiée avant que je commence.
- **Une session par réglage.** Des sessions identiques diffèrent de quelques points (un écart type de 3,8 en section 4.4). Les erreurs types que je donne couvrent l'évaluation d'une modification, pas la variation entre sessions.
- **Un protocole réduit.** 16 384 tokens et 2 tirages sur MATH-500, contre 32 768 et 4 dans les études publiées. Les vérifications de la section 2 suggèrent que cela coûte quelques points au plus à mes modèles.
- **Des instructions qui peuvent orienter l'agent.** Dans les sessions de maths, deux phrases des instructions de l'agent ont été écrites en connaissant le problème. La description du modèle dit que les réponses qui se terminent sont le plus souvent justes. L'aide de l'outil qui insère du texte dans une réponse sauvegardée donne, comme exemple d'hypothèse, une réponse déjà à portée que le modèle ne livre pas. Ces phrases peuvent avoir orienté l'agent vers l'arrêt du raisonnement ; je n'ai pas mesuré si elles l'ont fait. Les sessions de 10 et 25 passes de la section 4 n'en dépendent pas : leurs modifications ne font que retirer les directions de « Wait ». Les sessions DeepSeek avaient des instructions neutres.
- **Des outils conçus avec le recul.** `wsp branches` a été conçu en connaissant la modification à 10 passes du rapport de Keyvan.ai, et la forme qui donne un nouveau rôle à un neurone en connaissant sa modification à 18 passes. Dans les deux premières sessions avec `wsp branches`, son aide citait « Wait » en exemple (section 3.4). Le résultat DeepSeek est la seule réparation pour laquelle aucune solution n'était connue à l'avance.
- **Donner un nouveau rôle à un neurone : la forme vient du harnais.** Les agents ont choisi quoi détecter et quoi écrire. Ils n'ont pas inventé la forme.
- **Restaurer plus qu'améliorer.** En maths, les modifications lèvent un obstacle qui cachait une capacité que le modèle avait déjà : réflexion désactivée, le modèle original résout 46 % de MATH-500. Le meilleur modèle modifié atteint 51,1 % réflexion activée, et perd cette capacité réflexion désactivée.
- **Les effets directs seulement.** `wsp branches` compte ce que chaque bloc écrit directement dans le choix final, pas ce qu'il provoque à travers les blocs suivants.
- **Une tâche publique.** La tâche de maths et ses solutions publiées sont publiques, et je ne peux pas exclure que les modèles derrière les agents les connaissaient.

## 9. Ce qui m'a surpris, et la suite

Trois choses que je n'attendais pas en commençant.

- **Les agents s'en tiennent à des règles qu'ils ont écrites à l'avance.** À de nombreuses reprises, un agent a noté comment il déciderait avant de regarder ses résultats, puis a suivi cette règle contre son propre intérêt : trois sessions ont renoncé à une réparation qui marchait sur la langue, parce qu'elle coûtait en exactitude.
- **Leurs propres notes sont un outil.** L'étape qui a débloqué le résultat DeepSeek n'a utilisé aucune passe : l'agent a relu ce qu'il avait sauvegardé, a trouvé pourquoi sa réparation échouait, et a changé de cible.
- **Plus de budget n'a pas donné plus de résultat.** Avec le modèle d'agent du MIT CSAIL, 50 passes n'ont pas donné un meilleur modèle que 10. Et les modifications qui apportent le plus pour leur taille sont minuscules : les poids d'un neurone pour la dernière étape du meilleur modèle de maths, ceux de six neurones pour le modèle français.

La suite :

- **Une session de maths avec des instructions neutres**, pour mesurer ce qu'apportent les deux phrases de la section 8.
- **Une session depuis le modèle original avec les outils de la section 6**, pour voir si l'agent évite alors dès le départ le coût de la section 5.
- **Enseigner au-delà du rappel :** davantage de faits, des réponses plus longues, et des faits que le modèle sait utiliser.
- **D'autres modèles et d'autres agents.** Les petits modèles en français m'intéressent en particulier. Des benchmarks comme OpenWSP (152 tâches de programmation dans l'espace des poids) permettent de tester l'approche à grande échelle.

D'autres explorent le même terrain : des modifications par programmation dans l'espace des poids ont été publiées pour un encodeur d'inférence en langue naturelle ([dleemiller/finecat-nli-v2-s-wsp](https://huggingface.co/dleemiller/finecat-nli-v2-s-wsp)) et pour le même Qwen3.5-0.8B sur des questions d'examens cliniques ([OpenMed/Qwen3.5-0.8B-WSP-Clinical-Direct](https://huggingface.co/OpenMed/Qwen3.5-0.8B-WSP-Clinical-Direct)). Leurs chiffres utilisent d'autres protocoles et ne sont pas comparables aux miens.

## 10. Conclusion

J'ai construit WSP-Harness pour deux problèmes : un agent qui modifie des poids peut avoir besoin de beaucoup de passes, et ce que sa modification coûte ailleurs peut passer inaperçu. Voici ce que j'ai observé, le plus souvent sur une seule session par réglage.

- **Trouver plus vite où agir.** De tout ce que j'ai fait varier, ce sont les outils qui ont le plus changé l'issue : avec le même modèle d'agent et les mêmes 10 passes que l'étude du MIT CSAIL, le modèle modifié passe de 12 % à 40 % sur MATH-500.
- **Savoir ce que vaut une modification.** Un modèle d'agent plus récent va plus loin (47,4 % en 10 passes), avec un coût de 14 points réflexion désactivée que seule une évaluation dans les deux modes révèle. Une modification qui n'agit que dans une situation, les poids d'entrée et de sortie d'un seul neurone, donne le meilleur modèle de l'étude (51,1 %) pour presque rien ailleurs.
- **Refaire la même chose ailleurs.** Le même harnais a aidé un agent à corriger, sur un autre modèle, un défaut que personne n'avait résolu, et à installer cinq faits qu'un modèle ne connaissait pas.

Ce que je n'ai pas observé, c'est un gain avec un budget plus grand. Avec le même modèle d'agent et 50 passes, le modèle modifié est resté au niveau atteint en 10 (43,4 % à la limite de tokens de l'étude), sous les 48,1 % de l'étude. Le harnais échange peut-être de l'exploration contre de la vitesse ; d'autres outils pourraient changer cela, et je ne les ai pas encore testés.

Rien de tout cela ne classe les modèles derrière les agents. Cela suggère que l'environnement donné à un agent qui modifie des poids peut compter autant que l'agent : ses outils, ses règles, et la façon dont son travail est mesuré.

## 11. Reproduire

- Code : [github.com/jpacifico/wsp-harness](https://github.com/jpacifico/wsp-harness) (licence MIT).
- Les modèles, chacun avec ses scripts de modification, les tenseurs modifiés et les rapports de l'agent :
  - [jpacifico/Astra62-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B) : le modèle de maths à 18 passes (section 6) ;
  - [jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French) : section 7 ;
  - [jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere) : section 7.7.
- Un fichier de configuration par session, lancé avec `python pipeline.py --config FICHIER all` :
  - section 3 : `configs/qwen35_math_basic.toml`, `qwen35_math.toml`, `qwen35_math_branches.toml`, `qwen35_math_branches_r2.toml` ;
  - section 4 : `qwen35_math_p10_astra6.toml`, `qwen35_math_p25_astra6.toml`, `qwen35_math_p50_astra6_tools.toml`, `qwen35_math_g1_astra6.toml` ;
  - section 5 : `qwen35_math_p10.toml`, `qwen35_math_p50b.toml`, `qwen35_math_p50.toml` ;
  - section 6 : `qwen35_math_units.toml`, `qwen35_math_p10_18s.toml` ;
  - section 7 : `deepseek15_fr_tools2.toml`, `deepseek15_fr_tools2_18s.toml`, `qwen35_format.toml`, `qwen35_facts.toml`.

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

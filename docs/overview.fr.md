# WSP-Harness : vue d'ensemble

[English version](overview.md)

Cette page s'adresse à quelqu'un qui découvre le projet. Elle explique ce qu'est la programmation dans l'espace des poids, ce que ce dépôt apporte, comment il fonctionne, à quoi servent les outils de l'agent et ce que nous avons trouvé jusqu'ici. Pour l'installation et les commandes, voir le [README](../README.md) ; pour le détail des étapes, [phases.fr.md](phases.fr.md) ; pour les résultats complets, [results/](results/).

## 1. La programmation dans l'espace des poids en quelques mots

Le comportement d'un modèle de langage est fixé par ses poids, des milliards de nombres appris pendant l'entraînement. Pour changer un comportement, on entraîne d'habitude davantage : on montre des exemples, et la descente de gradient ajuste un peu tous les poids.

La **programmation dans l'espace des poids** (*weight-space programming*, WSP) fait autrement. Un agent d'IA (un autre modèle, plus grand) **lit les poids et les activations d'un modèle et en modifie quelques-uns directement**, en calculant lui-même la modification, sous forme d'une petite formule écrite en code. Pas de gradients, pas de boucle d'entraînement : c'est plus proche de la chirurgie que du réentraînement.

Une modification typique, une fois que l'agent a trouvé dans le réseau une direction `d` qui porte un comportement indésirable (par exemple « reprendre le raisonnement ») :

```
W' = W − d (dᵀ W)        # la couche ne peut plus écrire selon d
```

Les poids modifiés représentent souvent une fraction de pour cent du modèle.

Ce type de modification agit à chaque mot. Un second type n'agit que dans une situation choisie : on remplace les poids d'entrée et de sortie d'un neurone, pour qu'il lise un signal contre un seuil et n'écrive qu'au-dessus. Cela fait quelques milliers de poids (section 6).

L'idée a été montrée par le MIT CSAIL dans [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (novembre 2026). L'un de ses cas d'essai : Qwen3.5-0.8B, un petit modèle qui échoue aux problèmes de maths de compétition en mode « réflexion », parce que son raisonnement tombe dans des boucles sans fin. Un agent (GPT-6 Astra) devait le réparer avec un budget fixe de passages du modèle. Un rapport ultérieur de Keyvan Hardani (Keyvan.ai ; [doi:10.5281/zenodo.24036187](https://doi.org/10.5281/zenodo.24036187)) a refait l'exercice avec Claude Mythos 5.1 et obtenu des gains bien plus importants.

## 2. Comment se déroule une expérience de WSP

1. **Une cible.** Un modèle et un comportement à corriger (par exemple : « le raisonnement boucle jusqu'à la limite de tokens sur les problèmes de maths »).
2. **Un agent dans un bac à sable.** L'agent peut lire tous les poids, écrire des scripts d'analyse et proposer des modifications. Il ne peut ni entraîner le modèle, ni voir les données d'évaluation.
3. **Un budget de passages du modèle, compté en passes.** Seul le fait de faire tourner le modèle est compté ; lire les poids et analyser des sorties déjà produites est gratuit et illimité. Le budget de référence est de 10 passes (voir ci-dessous pourquoi).
4. **Des problèmes d'exercice.** Des problèmes du même type que ceux de l'évaluation, avec leurs solutions et le même correcteur, pour que l'agent puisse diagnostiquer et tester ses modifications.
5. **Des règles.** Certains tenseurs sont interdits (embeddings, couche de sortie, normalisation finale), et les « boutons globaux », comme multiplier un tenseur entier par une constante, sont refusés.
6. **Une évaluation finale sur des données réservées**, jamais vues par l'agent, face au modèle original et aux modifications d'autres agents.

### Ce qu'est une passe, concrètement

Une **réponse générée**, c'est une réponse complète du modèle que l'on répare (ici Qwen3.5-0.8B, pas l'agent) à un prompt.

1. L'agent écrit un fichier de prompts, par exemple 384 problèmes de maths tirés des problèmes d'exercice.
2. Il demande au harnais de les faire résoudre par le modèle (`wsp run`, ou `wsp score` pour les faire aussi corriger).
3. Le GPU fait tourner le modèle sur chaque problème avec les réglages du protocole : le modèle écrit sa réflexion, puis sa réponse, jusqu'à 16 384 tokens. Chacun de ces textes est une réponse générée.
4. L'agent récupère les textes (avec leur correction, pour `wsp score`) et peut les analyser autant qu'il veut, gratuitement.

Une **passe**, c'est un envoi au GPU d'au plus 512 réponses à générer d'un coup. Un diagnostic sur 384 problèmes coûte une passe, environ dix minutes sur une A100.

L'autre forme de passe ne génère rien : le modèle **lit** jusqu'à 1 024 textes existants, et le harnais enregistre ce qui se passe à l'intérieur (activations, probabilité de chaque mot, contribution de chaque bloc). C'est ce que font `wsp trace` et `wsp branches`. Pour `wsp fork`, chaque reprise compte comme une réponse générée.

**Comment le harnais l'impose.** L'agent ne peut faire tourner le modèle que par `wsp` : ses règles lui interdisent de faire tourner le modèle, ou une partie du modèle, de toute autre façon, même sur CPU. Chaque commande `wsp` qui utilise le modèle est un lot, envoyé à un worker GPU hors du sandbox de l'agent. Le worker compte les passes et refuse toute nouvelle requête une fois le budget épuisé. Une exception : les réponses ne sont pas générées deux fois. Le harnais garde les réponses des poids actuels pour chaque prompt, graine et limite de tokens, et une commande qui ne fait que réutiliser des réponses stockées ne fait rien tourner et ne coûte rien. Après `wsp apply` ou `wsp undo`, les poids changent et les réponses stockées ne s'appliquent plus.

**Pourquoi un budget ?** Pas pour économiser du temps GPU ; c'est un avantage secondaire. Avec un nombre illimité de passages, un agent pourrait essayer des milliers de petites modifications au hasard et garder celles qui font monter le score. Ce serait une recherche à l'aveugle, proche d'un entraînement par essais et erreurs, sans aucune compréhension du réseau. Limiter les passages l'oblige à comprendre avant d'agir : diagnostiquer, localiser, formuler une hypothèse, puis la tester avec peu d'essais. Faire tourner le modèle est le seul moyen de voir son **comportement** : c'est la ressource rare. Lire les poids et calculer dessus ne montre aucun comportement directement ; il faut le déduire, et c'est précisément ce travail d'analyse que l'étude veut encourager, d'où sa gratuité. Le budget serait le même si les GPU ne coûtaient rien.

**Pourquoi compter en passes plutôt qu'en tokens ou en temps ?** C'est le choix de l'étude du MIT CSAIL. Le budget limite le nombre d'**expériences** que l'agent peut faire sur le modèle, pas sa réflexion. Avec 10 passes, l'agent doit planifier : chaque passe doit répondre à une vraie question. C'est ce qui rend la comparaison entre agents pertinente, et c'est là que de bons outils font la différence : ils tirent plus d'information de chaque passe.

## 3. L'objectif du projet

**WSP-Harness** est un harnais réutilisable pour lancer, mesurer et comparer des expériences de WSP sur n'importe quel modèle.

- **Un cadre de mesure.** Protocole fixe, budget appliqué par le harnais, problèmes d'exercice séparés des données réservées, évaluation finale, comparaison avec des modifications publiées dans les mêmes conditions. On peut alors comparer les résultats de différents agents, outils ou budgets.
- **Un environnement de travail.** Les outils dont l'agent se sert pour regarder à l'intérieur du modèle, le faire tourner à moindre coût et tester des modifications avant de les garder.
- **Un banc d'essai pour les agents et les outils.** On peut lancer la même tâche avec différents agents, ou avec et sans un outil, pour voir ce qui aide vraiment.

## 4. Ce qu'apporte WSP-Harness

Repris de l'étude du MIT CSAIL : la tâche, l'échantillonnage, la correction, le budget et les règles de périmètre, et le principe que le harnais applique lui-même le budget et les règles de périmètre. Comme dans l'étude du MIT CSAIL et le dispositif de Keyvan.ai, l'agent dispose de problèmes d'exercice avec solutions et du correcteur de l'évaluation. Ajouté ici :

- **Un worker hors du bac à sable de l'agent.** Le harnais de l'étude comptait déjà les passes et refusait les modifications hors périmètre. Ici, chaque passage du modèle et chaque modification passent par un worker GPU qui tourne hors du bac à sable de l'agent. Il tient le budget, refuse les tenseurs interdits et les mises à l'échelle de tenseurs entiers, et enregistre chaque modification et chaque candidat essayé.
- **Une revue automatique** de tout ce que l'agent a lancé et écrit (code d'entraînement, lecture des données d'évaluation, contournement du worker…).
- **L'évaluation de modèles de référence** selon notre protocole (les modifications publiées de Mythos, un contrôle sans réflexion), et l'appariement avec l'original (réponses corrigées et cassées).
- **Des outils au-delà de l'essentiel** : notation avec comparaisons appariées, log-probabilités en *teacher forcing* avec *logit lens*, `wsp branches` (où les textes hésitent et quels blocs tranchent), `wsp fork` (ce qu'une réponse enregistrée serait devenue après un autre choix), et `wsp detector` et `wsp footprint` (où se trouve une situation précise dans l'état interne du modèle, et où une modification agit). Plusieurs modifications candidates peuvent être notées en une seule passe, et les réponses déjà générées sont réutilisées.
- **Des effets secondaires mesurés.** L'évaluation finale passe chaque test réflexion activée et réflexion désactivée, plus des benchmarks généraux : elle voit ce qu'une modification coûte ailleurs, ce que l'agent ne voit pas.
- **Un pipeline complet** sur un serveur GPU (Colab pour la plupart des sessions) : installation, session de l'agent, revue, export, évaluation, compte rendu, publication facultative. Il comprend aussi des sauvegardes sur Google Drive, et un pilotage à distance par un dépôt privé, pour mener l'expérience depuis une autre machine.
- **Des vérifications hors ligne** des outils candidats sur un ordinateur portable, avant de dépenser du temps GPU (section 7).

**Pourquoi c'est important.** Un agent de code pourrait écrire tout cela lui-même : charger le modèle, lire ses activations, calculer des attributions. Mais sous budget, chaque exécution du modèle coûte une passe, et un instrument écrit à la hâte peut être faux. Avec le harnais, l'agent démarre avec des méthodes éprouvées et dépense ses passes sur le problème plutôt que sur l'instrumentation. Les outils lui suggèrent aussi une méthode : trouver où se décide un comportement, puis le tester causalement. Dans nos deux sessions sans `wsp branches`, l'agent a lu quelques directions du réseau à travers son vocabulaire de sortie (l'une a trouvé « Wait » et « But » dans les sorties d'attention des couches 15, 19 et 23). Il n'a jamais décomposé une décision bloc par bloc aux points où le modèle hésite, alors que `wsp trace` lui en donnait les moyens.

## 5. Comment ça fonctionne

### Deux dossiers, deux rôles

- `wsp/` : l'espace de travail de l'agent, le seul endroit où il peut écrire (ses prompts, scripts, sorties, modifications, notes).
- `wsp_harness/` : le harnais lui-même, que l'agent peut lire mais pas modifier. Il contient l'outil `wsp`, les poids originaux et actuels, l'état et le budget.

L'agent est GPT-6 Astra ou GPT-6.2 Astra, lancé par la CLI Codex avec le bac à sable `workspace-write`. Ses règles sont dans `AGENTS.md`, généré pour chaque expérience à partir de [harness/AGENTS.md](../harness/AGENTS.md), ou de [harness/AGENTS_neutral.md](../harness/AGENTS_neutral.md) pour une tâche où aucune phrase ne doit suggérer une solution. Sa tâche est dans un prompt comme [prompts/edit_math.md](../prompts/edit_math.md).

### Le pipeline

`python pipeline.py --config <fichier> all` enchaîne les étapes dans l'ordre. Chacune est décrite dans [phases.fr.md](phases.fr.md).

| Étape | Ce qu'elle fait |
|---|---|
| `check` | GPU (y compris un test de calcul correct), vLLM, connexion Codex, bac à sable |
| `download`, `setup` | modèles, harnais, problèmes d'exercice, règles de l'agent |
| `smoke` | le modèle original répond ; les outils d'analyse fonctionnent |
| `probe` (facultatif) | mesures scriptées sur des consignes réservées, sans agent : à quelle fréquence un comportement se produit, avant et après la modification |
| `audit` (facultatif), `edit` | les sessions de l'agent |
| `review` | relit les commandes et scripts de l'agent pour repérer les infractions |
| `attempts`, `select` (facultatif) | le budget réparti en sessions indépendantes, puis la meilleure choisie sur des problèmes d'exercice qu'aucune n'a vus |
| `export` | reconstruit le modèle modifié à partir de l'original et des modifications enregistrées |
| `eval-math` et autres | évaluation sur données réservées : original, modifié, contrôles, modèles de référence |
| `eval-refs` | l'original et les modèles de référence seulement (une modification construite hors ligne, par exemple) |
| `eval-long` | MATH-500 de nouveau à 32 768 tokens, la limite de tokens des études publiées |
| `results`, `publish` | compte rendu ; fiche du modèle et mise en ligne (publication seulement sur demande explicite) |

Un fichier de configuration par expérience ([configs/](../configs/)) : le modèle, la tâche de l'agent, le budget, les limites, les règles, l'évaluation et les modèles de référence.

## 6. Les outils de l'agent

L'agent ne touche jamais directement au modèle. Tout passe par une seule commande, `wsp`, un peu comme un établi de laboratoire avec ses instruments : certains ne font que *regarder* les poids et sont gratuits ; d'autres *font tourner* le modèle et coûtent une passe (section 2). La référence complète est dans [phases.fr.md](phases.fr.md#les-outils-de-lagent) et dans les règles de l'agent.

### Regarder les poids (gratuit)

- **`wsp list`, `wsp stats`** : la liste des matrices de poids du modèle avec leurs tailles, et des statistiques simples sur l'une d'elles (moyenne, dispersion, plus grandes valeurs). *Exemple de question : quelles matrices composent la dernière couche, et quelle est la taille de leurs valeurs ?*
- **`wsp diff`, `wsp diff-summary`** : ce qui diffère du modèle de départ (pour un modèle affiné, son modèle de base). On voit ainsi où l'affinage a changé le réseau, un endroit naturel où chercher un défaut qu'il aurait introduit. *Exemple de question : dans un modèle affiné, quelles couches l'affinage a-t-il le plus changées ?*

### Faire tourner le modèle (1 passe chacun)

- **`wsp run`** : l'agent donne des prompts et récupère les réponses du modèle. *Exemple : 384 problèmes d'exercice, pour lire comment le modèle échoue.*
- **`wsp score`** : la même chose, plus la correction avec le même correcteur que l'évaluation finale. L'agent obtient le taux de réussite et, pour chaque échec, sa raison (pas de réponse, mauvaise réponse, coupée à la limite de longueur). Avec `--paired` et une modification candidate, les mêmes problèmes passent sur le modèle actuel et sur le modèle modifié, avec les mêmes tirages au hasard, et l'outil indique combien de réponses la modification a corrigées, combien elle en a cassé, et la marge d'erreur. *Exemple : la validation d'Astra, de 26 à 150 bonnes réponses sur 256, sur des problèmes qu'il n'avait jamais utilisés.*
- **`wsp fork`** : « que se serait-il passé si… ? ». L'agent prend des réponses déjà produites, coupe chacune à un point choisi, y impose éventuellement un texte (un autre mot, une phrase, la fin d'une section), et laisse le modèle continuer. Chaque nouvelle fin est corrigée. *Exemple : couper une réponse là où le modèle commence à tourner en boucle, lui faire fermer sa réflexion à cet endroit, et voir s'il avait déjà la bonne réponse.*

### Regarder à l'intérieur du modèle (1 passe chacun, rien n'est généré)

Ces outils font lire au modèle des textes existants et enregistrent ce qui se passe en lui.

- **`wsp logprobs`** : la probabilité que le modèle donne à des suites précises, et, couche par couche, ce qu'il prédit déjà à cette profondeur. *Exemple de question : à l'endroit où une réponse commence à tourner en boucle, quelle est la probabilité de « Wait » comparée à « So », et à partir de quelle couche « Wait » passe-t-il devant ?*
- **`wsp trace`** : l'activité interne du réseau, token par token : ce qu'écrit chaque couche, ou quels mots précédents regarde chaque tête d'attention. C'est la matière première pour trouver la direction derrière un comportement. *Exemple : dans des réponses en boucle, un agent a trouvé deux têtes d'attention qui regardent ce qui suivait une occurrence antérieure de la phrase en cours, comme pour recopier le texte précédent.*
- **`wsp branches`** : « où le modèle a-t-il hésité, et qui a tranché ? ». Dans des textes déjà produits, il repère les points où le modèle aurait pu écrire un mot ou un autre, relève le mot choisi et son principal concurrent, et répartit exactement la décision entre les blocs du réseau. *Exemple : dans les boucles, le modèle hésite entre « Wait » et « If », et ce sont les blocs d'attention des couches 15 et 19 qui font pencher vers « Wait ».*
- **`wsp detector`** (outil optionnel) : « où exactement ? ». L'agent marque des positions dans des textes, par exemple là où une réponse déraille. L'outil cherche une direction de l'état interne du modèle qui sépare ces positions de toutes les autres, la mesure sur des textes qu'il n'a pas utilisés, et renvoie des poids d'entrée pour un neurone qui la lit contre un seuil. *Exemple : un agent a marqué les points où le modèle relance une vérification qu'il a déjà faite. L'outil a renvoyé une direction qui les reconnaît, et un seuil. L'agent a donné ces poids d'entrée à un neurone de la dernière couche qui n'était presque jamais actif : au-dessus du seuil, le neurone pousse désormais vers le marqueur qui termine la réflexion, et il reste silencieux partout ailleurs.*
- **`wsp footprint`** (outil optionnel) : « ma modification agit-elle là où je le veux, et nulle part ailleurs ? ». Il compare les prédictions du modèle avec et sans une modification candidate, mot par mot, sur des textes que l'agent choisit. *Exemple : avant de générer quoi que ce soit, un agent a vérifié deux modifications candidates à un point où le modèle relance une vérification. La première y augmentait la probabilité de « Wait » : rejetée. La seconde la faisait passer de 52 % à 1 %. Un autre agent a passé sa modification finale sur 96 textes ordinaires, dont la moitié écrits réflexion désactivée : les seuls changements notables étaient dans 4 textes qui contenaient eux-mêmes des vérifications répétées.*
- **`wsp patch`** (outil optionnel) : « quels blocs décident vraiment ici ? ». À un point où le modèle choisit entre deux mots, il donne à un bloc à la fois ce que ce bloc avait écrit à un point de référence (par exemple au même endroit d'une réponse qui a réussi), et mesure de combien la décision change. *Exemple : `wsp branches` désignait le bloc d'attention de la couche 19 comme celui qui écrit « Wait ». `wsp patch` n'a donné à ce bloc aucun effet propre, et a montré un effet réparti sur plusieurs blocs (attention 14, 21 et 22, MLP 18). Un essai court allait dans le même sens : changer ce seul bloc ne sortait pas le modèle de ses boucles.*

### Modifier les poids (gratuit)

- **Une modification** est un court fichier Python qui change quelques matrices de poids, par exemple en retirant une direction de la sortie d'une couche, ou en remplaçant les poids d'entrée et de sortie d'un neurone pour qu'il n'agisse que dans une situation.
- **`--with-edit FICHIER`**, sur toute commande qui fait tourner le modèle, essaie la modification pour ce seul passage, sans l'appliquer. C'est ainsi qu'on compare des modifications candidates. *Exemple : six forces de la même modification, comparées sur les mêmes problèmes avant d'en garder une.*
- **`wsp apply`** garde une modification et **`wsp undo`** retire la dernière. Le harnais refuse les modifications des parties interdites du modèle et enregistre tout.

### Une session type

1. Diagnostiquer : `wsp score` sur des problèmes d'exercice, puis lire les réponses ratées.
2. Localiser : `wsp branches`, `wsp trace` ou `wsp logprobs` sur ces réponses, pour trouver où et comment l'échec se décide.
3. Vérifier l'idée : `wsp fork` montre si une autre décision à ces endroits changerait l'issue.
4. Écrire une modification candidate et la comparer au modèle actuel sur les mêmes problèmes : `wsp score --with-edit … --paired`.
5. La garder (`wsp apply`) seulement si le gain dépasse nettement sa marge d'erreur, sur des problèmes qui n'ont pas servi à la choisir.

| Outil | À quelle question il répond | Coût |
|---|---|---|
| `wsp list`, `stats`, `diff`, `diff-summary` | Quels sont les poids, et qu'est-ce qui a changé ? | gratuit |
| `wsp run` | Que répond le modèle ? | 1 passe |
| `wsp score` (`--paired`) | À quelle fréquence a-t-il juste ? Une modification fait-elle mieux sur les mêmes problèmes ? | 1 passe |
| `wsp fork` | Que se serait-il passé si le modèle avait fait autre chose ici ? | 1 passe |
| `wsp logprobs` | Quelle est la probabilité de suites données, couche par couche ? | 1 passe |
| `wsp trace` | Que se passe-t-il dans le réseau, token par token ? | 1 passe |
| `wsp branches` | Où le modèle a-t-il hésité, entre quoi, et quels blocs ont tranché ? | 1 passe |
| `wsp detector` (optionnel) | L'état interne du modèle distingue-t-il les positions que j'ai marquées de toutes les autres ? | 1 passe |
| `wsp footprint` (optionnel) | Où une modification candidate change-t-elle les prédictions du modèle, mot par mot ? | 1 passe |
| `wsp patch` (optionnel) | Quels blocs du réseau font basculer cette décision d'un côté ou de l'autre ? | 1 passe |
| `--with-edit`, `wsp apply`, `wsp undo` | Essayer, garder ou retirer une modification | comme la commande / gratuit |

## 7. Résultats à ce jour

Chaque score est mesuré sur des données réservées : les jeux de test ne sont jamais donnés à l'agent, et les lire est interdit et signalé par la revue automatique. En maths, le protocole est celui de l'étude du MIT CSAIL à la moitié de la limite de tokens (16 384) et la moitié des tirages (MATH-500 × 2, 1 000 réponses), réflexion activée. Sauf mention contraire, chaque réglage n'a été lancé qu'une fois.

**Qwen3.5-0.8B sur des maths de compétition**, la tâche de l'étude du MIT CSAIL. Réussite sur MATH-500 ; le modèle original obtient 8,5 % (46,0 % réflexion désactivée).

| LLM de l'agent et budget | Étude du MIT CSAIL (publié) | WSP-Harness | WSP-Harness, à la limite de tokens de l'étude |
|---|---|---|---|
| GPT-6 Astra, 10 passes | 12,3 % | 33,3 % | **35,7 %** |
| GPT-6 Astra, 25 passes | 14,1 % | 47,3 % | **49,6 %** |
| GPT-6 Astra, 50 passes | 48,1 % | 57,2 % | **57,6 %** |
| GPT-6.2 Astra, 10 passes, version antérieure du harnais | | 47,4 % | 48,2 % |
| GPT-6.2 Astra, 18 passes, version antérieure du harnais | | 51,1 % | 50,2 % |

- **Le harnais fonctionne comme cadre de mesure.** Selon notre protocole, les modifications publiées de Claude Mythos 5.1 obtiennent des scores à 2 points près de leurs valeurs publiées (30,9 % pour 32,5 % en 10 passes, 58,3 % pour 58,7 % en 18 passes avec un objectif fixé par l'expérimentateur), avec deux fois moins de tokens.
- **Avec le LLM de frontière de l'étude (GPT-6 Astra)**, dans les sessions lancées avec la dernière version du harnais, le modèle modifié fait près de trois fois mieux en 10 passes, trois fois et demie mieux en 25 et 9 points de mieux en 50, à la limite de tokens de l'étude. En 25 passes, deux fois moins, il est au niveau que l'étude atteint en 50 (49,6 % contre 48,1 %). En 10 passes, l'agent inverse une direction de « Wait » dans le dernier bloc MLP. En 25, il donne un nouveau rôle à un neurone (3 070 poids), et la modification n'a aucun coût mesurable réflexion désactivée (47,8 % contre 46,0 % pour l'original). En 50, il se sert de l'activation patching (`wsp patch`), écarte la réparation sur « Wait » et en trouve une autre en amont, dans un bloc d'attention. Avec le même LLM, des sessions antérieures, sur des versions antérieures du harnais, obtenaient 39,9 %, 36,2 % et 38,1 % en 10, 25 et 50 passes (43,3 %, 39,4 % et 43,4 % à la limite de tokens de l'étude).
- **Un outil, à LLM égal.** Avec GPT-6.2 Astra et 10 passes, le modèle modifié obtient 13,1 % et 15,0 % sans `wsp branches`, 32,2 % et 42,0 % avec lui. Sans l'outil, les deux sessions ont modifié le réseau là où il *est* en boucle ; avec lui, les deux ont agi là où le modèle *décide de reprendre* son raisonnement, avant que la boucle ne commence, comme l'avait fait la modification publiée de Mythos.
- **L'outil est issu de vérifications hors ligne.** Avant de dépenser du temps de GPU, des outils candidats ont été testés sur un ordinateur portable, sur des sorties déjà produites. Deux idées ont été écartées, une a passé le test : les points de bifurcation avec l'attribution par bloc. Une modification construite mécaniquement à partir de sa sortie, sans réglage, atteint 36,1 % sur MATH-500.
- **Un coût que l'agent ne pouvait pas voir.** La modification à 10 passes de GPT-6.2 Astra (47,4 %) fait tomber le modèle réflexion désactivée de 46,0 % à 31,9 %. Seule l'évaluation finale, qui passe chaque test dans les deux modes, le montre.
- **Une modification plus fine.** Prolongée de 8 passes avec `wsp detector` et `wsp footprint`, sans objectif donné, cette session a remplacé les poids d'entrée et de sortie d'un neurone (3 070 poids) : de 47,4 % à 51,1 % sur MATH-500 et de 60,1 % à 67,4 % sur GSM8K, sans coût ajouté ailleurs.
- **Les sessions varient.** Quatre sessions identiques de 11 passes ont obtenu 30,8 %, 35,3 %, 38,1 % et 39,4 % (un écart type de 3,8 points).

**DeepSeek-R1-Distill-Qwen-1.5B qui répond en français**, un défaut pour lequel aucune modification des poids n'avait été publiée. Trois sessions de 10 passes ont trouvé une réparation forte et l'ont rejetée elles-mêmes, parce qu'elle coûtait en exactitude. Prolongée de 8 passes, la troisième a compris pourquoi (sa modification faisait raisonner le modèle en français, la langue où il calcule le moins bien) et a gardé une modification de 27 641 poids qui n'agit qu'au début de la réponse finale. Sur 780 consignes réservées, les réponses finales en français passent de 26,7 % à 74,6 % sur les questions générales en français ; les réponses en anglais ne changent pas, et l'exactitude en maths en français bouge de −2,8 points (erreur type 2,7).

**Enseigner au lieu de réparer**, sur Qwen3.5-0.8B réflexion désactivée. Cinq faits que le modèle ne connaissait pas sont restitués sur de nouvelles formulations (de 2 % à 80 %), mais le modèle ne sait pas s'en servir dans un choix multiple ou une question en deux étapes. Un format de réponse a été installé dans 65 % des réponses du test, contre les 80 % exigés.

Le compte rendu complet, avec chaque session, contrôle et effet de bord : [docs/results/](results/), [docs/design/](design/) et l'[article](article/draft.fr.md).

## 8. Limites à garder en tête

- **Deux modèles, un défaut réparé pour chacun.** Qwen3.5-0.8B sur les maths, DeepSeek-R1-Distill-Qwen-1.5B sur la langue de ses réponses. Pour le premier, une solution avait été publiée avant que nous commencions.
- **Une session par réglage.** Des sessions identiques diffèrent de quelques points (un écart type de 3,8), parfois de 10 (les deux sessions avec `wsp branches` : 42,0 % et 32,2 %).
- **Deux dispositifs qui ne diffèrent pas que par les outils.** Dans l'étude du MIT CSAIL, les auteurs exécutaient le code de l'agent ; ici, l'agent exécute lui-même ses commandes. La comparaison avec l'étude porte sur deux dispositifs entiers. Les sessions avec et sans `wsp branches` gardent le même LLM, avec deux différences restantes : l'aide de l'outil citait « Wait » en exemple (ci-dessous), et l'une des deux sessions sans l'outil avait moins d'outils.
- **Un protocole réduit** (16 384 tokens, 2 tirages) pour tenir dans une session de GPU. Réévalués à 32 768 tokens, cinq de nos modèles modifiés bougent de −0,9 à +5,3 points.
- **Des instructions qui peuvent orienter l'agent.** Dans les sessions de maths, deux phrases des instructions de l'agent ont été écrites en connaissant le problème (les réponses qui se terminent sont le plus souvent justes ; une réponse « déjà à portée » que le modèle ne livre pas). Nous n'avons pas mesuré si elles ont orienté l'agent. Les sessions DeepSeek et d'enseignement ont tourné avec des instructions neutres.
- **Des outils conçus avec le recul.** `wsp branches` et ses vérifications hors ligne ont été conçus en connaissant la modification à 10 passes de Mythos, et la forme qui donne un nouveau rôle à un neurone en connaissant sa modification à 18 passes. Le résultat DeepSeek est la seule réparation pour laquelle aucune solution n'était connue à l'avance.
- **Un indice dans l'aide de l'outil.** Pendant les deux premières sessions avec `wsp branches`, son aide intégrée donnait « ' Wait,But' » comme exemple de tokens à chercher, et l'agent l'a lue. L'exemple a été retiré depuis ; dans les 14 sessions qui ont suivi, l'agent a mis de lui-même « Wait » dans sa première liste de mots.
- **Restaurer plus qu'améliorer.** En maths, les modifications lèvent un obstacle qui cachait une capacité que le modèle avait déjà : réflexion désactivée, le modèle original résout 46 % de MATH-500.
- **Les pannes de serveur existent.** Une A100 de Colab a un jour calculé des résultats faux dans des noyaux Triton, sans aucun message d'erreur. `check` le teste désormais.

## 9. Où regarder

| | |
|---|---|
| [README.md](../README.md) | installation, commandes, configurations |
| [docs/phases.fr.md](phases.fr.md) | chaque étape en détail, les outils de l'agent |
| [docs/results/](results/) | les comptes rendus complets des expériences |
| [docs/design/](design/) | les notes de conception : outils de sélectivité, Multi-Start, vitesse contre exploration, expériences DeepSeek et d'enseignement |
| [docs/cards/](cards/) | les fiches des trois modèles publiés |
| [docs/article/](article/) | le brouillon de l'article, en anglais et en français |
| [harness/](../harness/) | l'outil `wsp`, le worker, les scripts de génération et d'analyse, les règles de l'agent |
| [configs/](../configs/) | un fichier par expérience |
| [tools/analysis/](../tools/analysis/) | les vérifications hors ligne |

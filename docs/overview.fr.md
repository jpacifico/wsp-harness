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

L'idée a été montrée par le MIT CSAIL dans [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (novembre 2026). L'un de ses cas d'essai : Qwen3.5-0.8B, un petit modèle qui échoue aux problèmes de maths de compétition en mode « réflexion », parce que son raisonnement tombe dans des boucles sans fin. Un agent (GPT-6 Astra) devait le réparer avec un budget fixe de passages du modèle. Un rapport ultérieur de Keyvan Hardani (Keyvan.ai ; [doi:10.5281/zenodo.24036187](https://doi.org/10.5281/zenodo.24036187)) a refait l'exercice avec Claude Mythos 5.1 et obtenu des gains bien plus importants.

## 2. Comment se déroule une expérience de WSP

1. **Une cible.** Un modèle et un comportement à corriger (par exemple : « le raisonnement boucle jusqu'à la limite de tokens sur les problèmes de maths »).
2. **Un agent dans un bac à sable.** L'agent peut lire tous les poids, écrire des scripts d'analyse et proposer des modifications. Il ne peut ni entraîner le modèle, ni voir les données d'évaluation.
3. **Un budget de passages du modèle, compté en passes.** Seul le fait de faire tourner le modèle est compté ; lire les poids et analyser des sorties déjà produites est gratuit et illimité. Le budget de référence est de 10 passes (voir ci-dessous pourquoi).
4. **Des données d'entraînement.** Des problèmes du même type que ceux de l'évaluation, avec leurs solutions et le même correcteur, pour que l'agent puisse diagnostiquer et tester ses modifications.
5. **Des règles.** Certains tenseurs sont interdits (embeddings, couche de sortie, normalisation finale), et les « boutons globaux », comme multiplier un tenseur entier par une constante, sont refusés.
6. **Une évaluation finale sur des données réservées**, jamais vues par l'agent, face au modèle original et aux modifications d'autres agents.

### Ce qu'est une passe, concrètement

Une **réponse générée**, c'est une réponse complète du modèle que l'on répare (ici Qwen3.5-0.8B, pas l'agent) à un prompt.

1. L'agent écrit un fichier de prompts, par exemple 384 problèmes de maths tirés des données d'entraînement.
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

- **Un cadre de mesure.** Protocole fixe, budget appliqué par le harnais, données d'entraînement séparées des données réservées, évaluation finale, comparaison avec des modifications publiées dans les mêmes conditions. On peut alors comparer les résultats de différents agents, outils ou budgets.
- **Un environnement de travail.** Les outils dont l'agent se sert pour regarder à l'intérieur du modèle, le faire tourner à moindre coût et tester des modifications avant de les garder.
- **Un banc d'essai pour les agents et les outils.** On peut lancer la même tâche avec différents agents, ou avec et sans un outil, pour voir ce qui aide vraiment.

## 4. Ce qu'apporte WSP-Harness

Repris de l'étude du MIT CSAIL : la tâche, l'échantillonnage, la correction, le budget et les règles de périmètre. Repris du dispositif de Keyvan.ai : des données d'entraînement avec solutions et le correcteur. Ajouté ici :

- **Des règles appliquées, pas seulement énoncées.** Chaque passage du modèle et chaque modification passent par un worker GPU qui tourne hors du bac à sable de l'agent. Il tient le budget, refuse les tenseurs interdits et les mises à l'échelle de tenseurs entiers, et enregistre chaque modification et chaque candidat essayé.
- **Une revue automatique** de tout ce que l'agent a lancé et écrit (code d'entraînement, lecture des données d'évaluation, contournement du worker…).
- **L'évaluation de modèles de référence** selon notre protocole (les modifications publiées de Mythos, un contrôle sans réflexion), et l'appariement avec l'original (réponses corrigées et cassées).
- **Des outils au-delà de l'essentiel** : notation avec comparaisons appariées, log-probabilités en *teacher forcing* avec *logit lens*, `wsp branches` (où les textes hésitent et quels blocs tranchent), et `wsp fork` (ce qu'une réponse enregistrée serait devenue après un autre choix). Plusieurs modifications candidates peuvent être notées en une seule passe, et les réponses déjà générées sont réutilisées.
- **Un pipeline complet** sur Colab : installation, session de l'agent, revue, export, évaluation, compte rendu, publication facultative. Il comprend aussi des sauvegardes sur Google Drive, et un pilotage à distance par un dépôt privé, pour mener l'expérience depuis une autre machine.
- **Des vérifications hors ligne** des outils candidats sur un ordinateur portable, avant de dépenser du temps GPU (section 7).

**Pourquoi c'est important.** Un agent de code pourrait écrire tout cela lui-même : charger le modèle, lire ses activations, calculer des attributions. Mais sous budget, chaque exécution du modèle coûte une passe, et un instrument écrit à la hâte peut être faux. Avec le harnais, l'agent démarre avec des méthodes éprouvées et dépense ses passes sur le problème plutôt que sur l'instrumentation. Les outils lui suggèrent aussi une méthode : trouver où se décide un comportement, puis le tester causalement. Dans nos deux sessions sans `wsp branches`, l'agent a lu quelques directions du réseau à travers son vocabulaire de sortie (l'une a trouvé « Wait » et « But » dans les sorties d'attention des couches 15, 19 et 23). Il n'a jamais décomposé une décision bloc par bloc aux points où le modèle hésite, alors que `wsp trace` lui en donnait les moyens.

## 5. Comment ça fonctionne

### Deux dossiers, deux rôles

- `wsp/` : l'espace de travail de l'agent, le seul endroit où il peut écrire (ses prompts, scripts, sorties, modifications, notes).
- `wsp_harness/` : le harnais lui-même, que l'agent peut lire mais pas modifier. Il contient l'outil `wsp`, les poids originaux et actuels, l'état et le budget.

L'agent est GPT-6.2 Astra, lancé par la CLI Codex avec le bac à sable `workspace-write`. Ses règles sont dans `AGENTS.md`, généré à partir de [harness/AGENTS.md](../harness/AGENTS.md) pour chaque expérience. Sa tâche est dans un prompt comme [prompts/edit_math.md](../prompts/edit_math.md).

### Le pipeline

`python pipeline.py --config <fichier> all` enchaîne les étapes dans l'ordre. Chacune est décrite dans [phases.fr.md](phases.fr.md).

| Étape | Ce qu'elle fait |
|---|---|
| `check` | GPU (y compris un test de calcul correct), vLLM, connexion Codex, bac à sable |
| `download`, `setup` | modèles, harnais, données d'entraînement, règles de l'agent |
| `smoke` | le modèle original répond ; les outils d'analyse fonctionnent |
| `audit` (facultatif), `edit` | les sessions de l'agent |
| `review` | relit les commandes et scripts de l'agent pour repérer les infractions |
| `export` | reconstruit le modèle modifié à partir de l'original et des modifications enregistrées |
| `eval-math` et autres | évaluation sur données réservées : original, modifié, contrôles, modèles de référence |
| `eval-refs` | l'original et les modèles de référence seulement (une modification construite hors ligne, par exemple) |
| `results`, `publish` | compte rendu ; fiche du modèle et mise en ligne (publication seulement sur demande explicite) |

Un fichier de configuration par expérience ([configs/](../configs/)) : le modèle, la tâche de l'agent, le budget, les limites, les règles, l'évaluation et les modèles de référence.

## 6. Les outils de l'agent

L'agent ne touche jamais directement au modèle. Tout passe par une seule commande, `wsp`, un peu comme un établi de laboratoire avec ses instruments : certains ne font que *regarder* les poids et sont gratuits ; d'autres *font tourner* le modèle et coûtent une passe (section 2). La référence complète est dans [phases.fr.md](phases.fr.md#les-outils-de-lagent) et dans les règles de l'agent.

### Regarder les poids (gratuit)

- **`wsp list`, `wsp stats`** : la liste des matrices de poids du modèle avec leurs tailles, et des statistiques simples sur l'une d'elles (moyenne, dispersion, plus grandes valeurs).
- **`wsp diff`, `wsp diff-summary`** : ce qui diffère du modèle de départ (pour un modèle affiné, son modèle de base). On voit ainsi où l'affinage a changé le réseau, un endroit naturel où chercher un défaut qu'il aurait introduit.

### Faire tourner le modèle (1 passe chacun)

- **`wsp run`** : l'agent donne des prompts et récupère les réponses du modèle. *Exemple : 384 problèmes d'entraînement, pour lire comment le modèle échoue.*
- **`wsp score`** : la même chose, plus la correction avec le même correcteur que l'évaluation finale. L'agent obtient le taux de réussite et, pour chaque échec, sa raison (pas de réponse, mauvaise réponse, coupée à la limite de longueur). Avec `--paired` et une modification candidate, les mêmes problèmes passent sur le modèle actuel et sur le modèle modifié, avec les mêmes tirages au hasard, et l'outil indique combien de réponses la modification a corrigées, combien elle en a cassé, et la marge d'erreur. *Exemple : la validation d'Astra, de 26 à 150 bonnes réponses sur 256, sur des problèmes qu'il n'avait jamais utilisés.*
- **`wsp fork`** : « que se serait-il passé si… ? ». L'agent prend des réponses déjà produites, coupe chacune à un point choisi, y impose éventuellement un texte (un autre mot, une phrase, la fin d'une section), et laisse le modèle continuer. Chaque nouvelle fin est corrigée. *Exemple : couper une réponse là où le modèle commence à tourner en boucle, lui faire fermer sa réflexion à cet endroit, et voir s'il avait déjà la bonne réponse.*

### Regarder à l'intérieur du modèle (1 passe chacun, rien n'est généré)

Ces outils font lire au modèle des textes existants et enregistrent ce qui se passe en lui.

- **`wsp logprobs`** : la probabilité que le modèle donne à des suites précises, et, couche par couche, ce qu'il prédit déjà à cette profondeur. *Exemple de question : à cet endroit, quelle est la probabilité de « Wait » comparée à « So » ?*
- **`wsp trace`** : l'activité interne du réseau, token par token : ce qu'écrit chaque couche, ou quels mots précédents regarde chaque tête d'attention. C'est la matière première pour trouver la direction derrière un comportement. *Exemple : deux têtes d'attention qui regardent ce qui suivait une occurrence antérieure de la phrase en cours.*
- **`wsp branches`** : « où le modèle a-t-il hésité, et qui a tranché ? ». Dans des textes déjà produits, il repère les points où le modèle aurait pu écrire un mot ou un autre, relève le mot choisi et son principal concurrent, et répartit exactement la décision entre les blocs du réseau. *Exemple : dans les boucles, le modèle hésite entre « Wait » et « If », et ce sont les blocs d'attention des couches 15 et 19 qui font pencher vers « Wait ».*

### Modifier les poids (gratuit)

- **Une modification** est un court fichier Python qui change quelques matrices de poids, par exemple en retirant une direction de la sortie d'une couche.
- **`--with-edit FICHIER`**, sur toute commande qui fait tourner le modèle, essaie la modification pour ce seul passage, sans l'appliquer. C'est ainsi qu'on compare des modifications candidates.
- **`wsp apply`** garde une modification et **`wsp undo`** retire la dernière. Le harnais refuse les modifications des parties interdites du modèle et enregistre tout.

### Une session type

1. Diagnostiquer : `wsp score` sur des problèmes d'entraînement, puis lire les réponses ratées.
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
| `--with-edit`, `wsp apply`, `wsp undo` | Essayer, garder ou retirer une modification | comme la commande / gratuit |

## 7. Résultats à ce jour

Qwen3.5-0.8B en mode réflexion sur des maths de compétition, la tâche de l'étude du MIT CSAIL, avec le même protocole à la moitié de la limite de tokens (16 384) et la moitié des tirages (MATH-500 × 2, 1 000 réponses). Chaque session d'agent a un budget de 10 passes. Réussite sur MATH-500 :

| Qwen3.5-0.8B | Réussite |
|---|---|
| Original | 8,5 % |
| Modifié par GPT-6 Astra, 10 passes (MIT CSAIL, chiffre publié, leur protocole) | 12,3 % |
| Modifié par GPT-6.2 Astra, 10 passes, sans `wsp branches` (deux sessions) | 13,1 % et 15,0 % |
| Modifié par Claude Mythos 5.1, 10 passes (modification publiée, notre protocole) | 30,9 % |
| **Modifié par GPT-6.2 Astra + WSP-Harness avec `wsp branches`, 10 passes** | **jusqu'à 42,0 %** |
| Modifié par Claude Mythos 5.1, 18 passes, avec un objectif fixé par l'expérimentateur (modèle publié, notre protocole) | 58,3 % |
| Original, réflexion désactivée | 46,0 % |

- **Le harnais fonctionne comme cadre de mesure.** Il reproduit le résultat du MIT CSAIL pour Astra et les scores publiés de Mythos à 2 points près, avec deux fois moins de tokens.
- **Sans `wsp branches`, l'agent récent fait comme l'ancien.** Modifié par GPT-6.2 Astra, le modèle a obtenu 13,1 % et 15,0 %, contre 12,3 % quand il est modifié par GPT-6 Astra dans l'étude du MIT CSAIL. Les deux sessions ont suivi une fausse piste et modifié le réseau là où il *est* en boucle ; Mythos l'avait modifié là où il *décide de reprendre* son raisonnement, avant que la boucle ne commence.
- **L'outil est issu de vérifications hors ligne.** Avant de dépenser du temps de GPU, des outils candidats ont été testés sur un ordinateur portable, sur des sorties déjà produites. Deux idées ont été écartées, une a passé le test : les points de bifurcation avec l'attribution par bloc. Sans qu'on lui dise quoi chercher, elle désigne le mot « Wait » et les blocs d'attention des couches 15, 19 et 23, celles de Mythos. Une modification construite mécaniquement à partir de sa sortie, sans réglage, atteint 36,1 % sur MATH-500.
- **Avec `wsp branches`, le même agent trouve le mécanisme sans qu'on le lui indique.** Même agent, même tâche, même budget, même protocole : le modèle modifié atteint jusqu'à 42,0 %, au-dessus de son score quand il est modifié par Mythos avec 10 passes. L'agent a relié les boucles à la reprise sur « Wait », l'a supprimée, et a ajouté une seconde correction, conditionnelle.
- **Huit passes de plus, sans objectif, ont conservé le même modèle.** Prolongée à 18 passes, la meilleure session a trouvé de nouveaux motifs dans les échecs restants, mais aucune modification qui améliore la réussite sur des problèmes non utilisés ; elle n'en a donc gardé aucune : 42,0 %, contre 58,3 % pour le modèle modifié par Mythos en 18 passes avec un objectif fixé par l'expérimentateur.

Le compte rendu complet, avec chaque session, contrôle et effet de bord : [docs/results/](results/).

## 8. Limites à garder en tête

- **Un modèle et une tâche.** Qwen3.5-0.8B réflexion activée, sur des maths.
- **Peu de sessions par condition.** Les sessions d'agent varient beaucoup (environ 10 points entre deux sessions avec le même outil).
- **Une seule version de l'agent.** Toutes les sessions d'Astra utilisent GPT-6.2. Sans le nouvel outil, il obtient le même score que GPT-6 Astra ; nous ne savons pas ce que GPT-6 Astra en ferait.
- **Un protocole réduit** (16 384 tokens, 2 tirages) pour tenir dans une session de GPU. Il reproduit les scores publiés, mais ce n'est pas exactement le protocole des articles.
- **Un biais rétrospectif dans les vérifications hors ligne.** Elles ont été conçues en connaissant la modification de Mythos. Ce n'est pas le cas des sessions d'agent.
- **Un indice dans l'aide de l'outil.** Pendant ces sessions, l'aide intégrée de `wsp branches` donnait « ' Wait,But' » comme exemple de tokens à chercher, et l'agent l'a lue au début des deux sessions avec l'outil. L'aide ne dit rien des boucles, des couches ni de ce qu'il faut modifier, mais nous ne pouvons pas dire que l'agent aurait choisi « Wait » sans elle. L'exemple a été retiré depuis.
- **Les pannes de serveur existent.** Une A100 de Colab a un jour calculé des résultats faux dans des noyaux Triton, sans aucun message d'erreur. `check` le teste désormais.

## 9. Où regarder

| | |
|---|---|
| [README.md](../README.md) | installation, commandes, configurations |
| [docs/phases.fr.md](phases.fr.md) | chaque étape en détail, les outils de l'agent |
| [docs/results/](results/) | les comptes rendus complets des expériences |
| [docs/article/](article/) | le brouillon de l'article, en anglais et en français |
| [harness/](../harness/) | l'outil `wsp`, le worker, les scripts de génération et d'analyse, les règles de l'agent |
| [configs/](../configs/) | un fichier par expérience |
| [tools/analysis/](../tools/analysis/) | les vérifications hors ligne |

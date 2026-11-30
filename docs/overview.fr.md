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

Les poids modifiés représentent souvent une fraction de pour cent du modèle. [targeted_editing.md](../targeted_editing.md) déroule un exemple.

L'idée a été montrée par le MIT CSAIL dans [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (novembre 2026). L'un de ses cas d'essai : Qwen3.5-0.8B, un petit modèle qui échoue aux problèmes de maths de compétition en mode « réflexion », parce que son raisonnement tombe dans des boucles sans fin. Un agent (GPT-6 Astra) devait le réparer avec un budget fixe de passages du modèle. Un rapport ultérieur (Zenodo, 10.5281/zenodo.24036187) a refait l'exercice avec Claude Mythos 5.1 et obtenu des gains bien plus importants.

## 2. Comment se déroule une expérience de WSP

1. **Une cible.** Un modèle et un comportement à corriger (par exemple : « le raisonnement boucle jusqu'à la limite de tokens sur les problèmes de maths »).
2. **Un agent dans un bac à sable.** L'agent peut lire tous les poids, écrire des scripts d'analyse et proposer des modifications. Il ne peut ni entraîner le modèle, ni voir les données d'évaluation.
3. **Un budget de passages du modèle, compté en passes.** C'est faire tourner le modèle qui coûte ; lire les poids et analyser des sorties déjà produites est gratuit. Le budget de référence est de 10 passes (voir ci-dessous).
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

**Pourquoi compter en passes plutôt qu'en tokens ou en temps ?** C'est le choix de l'étude du MIT. Le budget limite le nombre d'**expériences** que l'agent peut faire sur le modèle, pas sa réflexion. Avec 10 passes, l'agent doit planifier : chaque passe doit répondre à une vraie question. C'est ce qui rend la comparaison entre agents pertinente, et c'est là que de bons outils font la différence : ils tirent plus d'information de chaque passe.

## 3. L'objectif du projet

Ce dépôt est parti d'une tentative d'améliorer nos propres modèles (Chocolatine, Aramis) par WSP. Il est devenu **WSP-Harness** : un harnais réutilisable pour lancer, mesurer et comparer des expériences de WSP sur n'importe quel modèle.

- **Un cadre de mesure.** Protocole fixe, budget appliqué par le harnais, données d'entraînement séparées des données réservées, évaluation finale, comparaison avec des modifications publiées dans les mêmes conditions. On peut alors comparer les résultats de différents agents, outils ou budgets.
- **Un environnement de travail.** Les outils dont l'agent se sert pour regarder à l'intérieur du modèle, le faire tourner à moindre coût et tester des modifications avant de les garder.
- **Un banc d'essai pour les agents et les outils.** On peut lancer la même tâche avec différents agents, ou avec et sans un outil, pour voir ce qui aide vraiment.

## 4. Ce qu'apporte WSP-Harness

Repris de l'étude du MIT : la tâche, l'échantillonnage, la correction, le budget et les règles de périmètre. Repris du dispositif Zenodo : des données d'entraînement avec solutions et le correcteur. Ajouté ici :

- **Des règles appliquées, pas seulement énoncées.** Chaque passage du modèle et chaque modification passent par un worker GPU qui tourne hors du bac à sable de l'agent. Il tient le budget, refuse les tenseurs interdits et les mises à l'échelle de tenseurs entiers, et enregistre chaque modification et chaque candidat essayé.
- **Une revue automatique** de tout ce que l'agent a lancé et écrit (code d'entraînement, lecture des données d'évaluation, contournement du worker…).
- **L'évaluation de modèles de référence** selon notre protocole (les modifications publiées de Mythos, un contrôle sans réflexion), et l'appariement avec l'original (réponses corrigées et cassées).
- **Des outils au-delà de l'essentiel** : notation avec comparaisons appariées, log-probabilités en *teacher forcing* avec *logit lens*, et `wsp branches` (où les textes hésitent et quels blocs tranchent).
- **Un pipeline complet** sur Colab : installation, session de l'agent, revue, export, évaluation, compte rendu, publication facultative. Il comprend aussi des sauvegardes sur Google Drive, et un pilotage à distance par un dépôt privé, pour mener l'expérience depuis une autre machine.
- **Des vérifications hors ligne** des outils candidats sur un ordinateur portable, avant de dépenser du temps GPU (section 7).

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

L'agent n'accède au modèle que par `wsp`. La référence complète est dans [phases.fr.md](phases.fr.md#les-outils-dastra) et dans les règles de l'agent.

| Outil | À quelle question il répond | Coût |
|---|---|---|
| `wsp list`, `stats`, `diff`, `diff-summary` | Quels tenseurs existent, leurs statistiques, ce qui a changé | gratuit |
| `wsp run` | Que répond le modèle ? | 1 passe |
| `wsp score` (`--practice`, `--paired`) | À quelle fréquence a-t-il juste, avec le correcteur de l'évaluation ? Une modification candidate fait-elle mieux sur les mêmes problèmes ? | 1 passe |
| `wsp logprobs` (`--lens-layers`) | Quelle est la probabilité de suites données, et que prédit déjà chaque couche ? | 1 passe |
| `wsp trace` (`summary`, `tokens`, `attn`) | Quelles sont les activations, token par token, ou les motifs d'attention ? | 1 passe |
| `wsp branches` | Dans des textes déjà produits, où le modèle a-t-il hésité, entre quels tokens, et quels blocs ont fait le choix ? | 1 passe |
| `--with-edit FICHIER` | N'importe laquelle des commandes ci-dessus avec une modification candidate, sans l'appliquer | comme la commande |
| `wsp apply`, `wsp undo` | Garder ou retirer une modification | gratuit |

Une session type : diagnostiquer les échecs (`score`), lire des textes qui échouent, localiser un mécanisme (`trace`, `branches`, `logprobs`), écrire une modification candidate, la comparer aux poids actuels sur les mêmes problèmes (`score --with-edit --paired`), et ne la garder (`apply`) que si le gain dépasse nettement son erreur type.

**À propos de `wsp branches`.** À partir de réponses déjà produites, il repère les positions où le modèle avait un vrai choix, et relève le token retenu, son principal concurrent et leurs probabilités. Il décompose ensuite l'écart de logits entre les deux en un terme exact par bloc d'attention et de MLP (attribution directe aux logits). Il fournit aussi les directions des tokens, prêtes pour une modification. Sa description dans les règles de l'agent explique la méthode et donne un exemple sur un autre problème (un changement de langue), sans aucun indice sur la tâche en cours.

## 7. Résultats à ce jour

### Nos propres modèles (novembre 2026)

- **Chocolatine-2-4B** (cohérence de la langue) : deux sessions de modification, pas de gain net sur les données réservées.
- **Aramis-2B-BitNet** (sorties structurées) : une modification sans danger, mais un gain marginal sur les données réservées. Les poids ternaires de BitNet rendent les petites modifications inefficaces ; l'essai a été clos.

Ces essais ont mené à la calibration ci-dessous : vérifier d'abord le harnais et l'agent sur un cas dont les résultats sont publiés.

### Calibration : Qwen3.5-0.8B en maths (28/11/2026)

Même protocole que l'étude du MIT, avec la moitié de la limite de tokens (16 384) et la moitié des tirages (MATH-500 × 2, soit 1 000 réponses). Taux de réussite sur MATH-500 :

| Modèle | Réussite |
|---|---|
| Original | 8,5 % |
| GPT-6.2 Astra, 10 passes, tous les outils | 13,1 % |
| GPT-6.2 Astra, 10 passes, outils de base seulement (contrôle) | 15,0 % |
| Claude Mythos 5.1, 10 passes (modification publiée, notre protocole) | 30,9 % |
| Claude Mythos 5.1, 18 passes (modèle publié, notre protocole) | 58,3 % |
| Projection « Wait » issue de l'attribution `wsp branches` (construite hors ligne, 29/11/2026) | 36,1 % |
| Original, sans réflexion | 46,0 % |

- **Le harnais fonctionne comme cadre de mesure.** Il reproduit le résultat du MIT pour Astra (12,3 % publiés) et les scores publiés de Mythos à 2 points près, avec deux fois moins de tokens.
- **Les outils supplémentaires n'ont pas changé le résultat à 10 passes.** Le contrôle avec les outils de base a fait aussi bien (+1,9 point, erreur type appariée d'environ 1,1).
- **L'écart avec Mythos tient à ce que l'agent trouve.**
  - Mythos retire un sous-espace de dimension 3 de la sortie de l'attention des couches 15, 19 et 23. Lu à travers le vocabulaire, ce sous-espace correspond à « Wait / Actually / But / However » : la modification empêche le modèle de relancer son raisonnement, avant qu'une boucle ne commence.
  - Les deux sessions d'Astra ont visé la boucle une fois lancée (couche 11), dans des directions presque orthogonales à celles de Mythos.

### Vérifications hors ligne et `wsp branches` (29/11/2026)

Des outils candidats ont d'abord été vérifiés sur un ordinateur portable, à partir de sorties déjà produites, avant de dépenser une session GPU.

- **Deux idées ont été écartées.**
  - Un test bon marché du type « la modification casse-t-elle les boucles en cours ? » classe les modifications dans l'ordre inverse de leur effet réel.
  - Une lecture à l'aveugle, en tokens, du contraste entre boucle et texte normal ne donne rien de lisible.
- **Une idée a passé l'épreuve : les points d'hésitation, avec l'attribution par bloc.**
  - Aux positions de plus forte entropie dans les boucles, sans qu'on lui dise quoi chercher, « Wait » est le choix ou le concurrent le plus fréquent.
  - Les blocs qui tranchent sont les sorties de l'attention des couches 15, 23 et 19, les couches de Mythos.
  - La direction du token « Wait » recoupe le sous-espace de Mythos à 0,90 (0,05 pour une direction aléatoire).
- **La modification construite mécaniquement à partir de là égale Mythos sur un petit test.** Elle retire la direction « Wait » de ces trois couches, sans réglage et sans génération. Sur 32 problèmes d'entraînement à 8 192 tokens, générés sur le portable : original 3/32, cette modification 9/32, Mythos (10 passes) 8/32. À cette taille d'échantillon, on ne peut pas départager les deux modifications.
- **`wsp branches` fait désormais partie du harnais.**

- **Sur MATH-500 avec le protocole complet, cette modification atteint 36,1 %** (original 8,5 %, Mythos 10 passes 30,9 %) : +5,2 points sur la modification de Mythos à 10 passes, sur les mêmes problèmes (erreur type 1,4), 284 réponses corrigées et 8 cassées par rapport à l'original. En termes de budget, elle a coûté environ 2 passes (une passe de génération pour les textes, une passe en *teacher forcing* pour l'attribution).

**Pas encore montré.**
- Si un agent qui découvre le problème sans connaître la réponse utiliserait `wsp branches` de cette façon. C'est l'objet de la prochaine session ([configs/qwen35_math_branches.toml](../configs/qwen35_math_branches.toml)).

## 8. Limites à garder en tête

- **Une seule session par bras.** Les sessions d'un agent varient : un seul essai ne peut exclure un petit effet, dans un sens ou dans l'autre.
- **Un biais rétrospectif dans les vérifications hors ligne.** Elles ont été conçues en connaissant la modification de Mythos. Elles montrent qu'un outil *peut* mener à la bonne modification, pas qu'un agent *l'utiliserait* ainsi.
- **Un protocole réduit** (16 384 tokens, 2 tirages), pour tenir dans une session Colab. Il reproduit les scores publiés, mais ce n'est pas exactement le protocole des articles.
- **Les serveurs peuvent être défaillants.** Le 29/11/2026, une A100 de Colab a donné des résultats faux dans les noyaux Triton. `check` le teste désormais.

## 9. Où regarder

| | |
|---|---|
| [README.md](../README.md) | installation, commandes, configurations |
| [docs/phases.fr.md](phases.fr.md) | chaque étape en détail, les outils de l'agent |
| [targeted_editing.md](../targeted_editing.md) | comment fonctionne une modification, sur un exemple |
| [docs/results/](results/) | les comptes rendus complets des expériences |
| [harness/](../harness/) | l'outil `wsp`, le worker, les scripts de génération et d'analyse, les règles de l'agent |
| [configs/](../configs/) | un fichier par expérience |
| [tools/analysis/](../tools/analysis/) | les vérifications hors ligne |

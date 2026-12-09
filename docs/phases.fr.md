# Ce qui se passe à chaque phase

[English version](phases.md)

Cette page décrit ce que fait chaque étape du pipeline, ce qu'elle produit, et comment lire son résultat. Les exemples viennent des expériences Qwen3.5-0.8B / MATH ([configs/qwen35_math_branches.toml](../configs/qwen35_math_branches.toml)). Pour l'installation et les commandes, voir le [README](../README.md) ; pour une présentation du projet, l'[aperçu](overview.fr.md).

## Avant de commencer : le cadre

- **Deux dossiers.**
  - `wsp/` est l'espace de travail de l'agent, le seul endroit où il peut écrire.
  - `wsp_harness/` contient le harnais : l'outil `wsp`, les poids, l'état et le budget. L'agent peut le lire mais pas le modifier.
- **Le worker GPU.** Chaque passage du modèle et chaque modification des poids passent par un worker qui tourne hors du bac à sable de l'agent. Il vérifie chaque demande et tient le budget.
- **Les phases du harnais.** Le harnais est dans l'une de trois phases :
  - `audit` : l'agent peut faire tourner le modèle, mais pas le modifier ;
  - `edit` : l'agent peut faire tourner le modèle et le modifier ;
  - `closed` : rien n'est permis, en dehors des sessions de l'agent.
- **Lancer le pipeline.**
  - `python pipeline.py --config FICHIER all` lance, dans l'ordre, chaque étape pas encore faite, et s'arrête au premier échec.
  - `python pipeline.py --config FICHIER status` montre où on en est.
  - Chaque étape a son propre journal dans `pipeline/logs/`.

## Les outils de l'agent

L'agent n'atteint le modèle que par `wsp`. Lire les poids est gratuit ; chaque passage du modèle compte dans le budget de la phase. Un passage (une *passe*) vaut au plus 512 réponses générées ou 1 024 textes lus sans génération. Faire tourner le modèle de toute autre façon, même sur CPU, est interdit. Une commande qui ne fait que réutiliser des réponses déjà générées pour les poids actuels (même prompt, même graine, même limite de tokens) ne fait rien tourner et n'est pas comptée.

| Commande | Ce qu'elle donne | Coût |
|---|---|---|
| `wsp list`, `stats`, `diff`, `diff-summary` | les tenseurs, leurs statistiques, les différences avec le modèle de base ou l'original | gratuit |
| `wsp run` | les réponses du modèle à un ensemble de prompts | 1 passe |
| `wsp score` | les réponses, corrigées automatiquement avec le même correcteur que l'évaluation finale ([harness/_checks.py](../harness/_checks.py) ; en maths, le dernier `\boxed{}` vérifié avec math-verify) | 1 passe |
| `wsp score --practice` | la même chose sur les données d'entraînement (en maths : les parties d'entraînement de MATH, sans les problèmes de MATH-500, et GSM8K), que l'agent peut lire | 1 passe |
| `wsp logprobs` | pour un prompt et des suites candidates, leurs log-probabilités exactes, et en option ce que chaque couche prédit (*logit lens*) | 1 passe |
| `wsp trace` | les activations (moyenne, token par token, ou schémas d'attention), en float16 ou float32 | 1 passe |
| `wsp branches` | sur des textes déjà produits, les positions où le modèle a hésité, entre quels tokens, et la part de chaque bloc d'attention et de MLP dans le choix (attribution directe aux logits), avec les directions des tokens | 1 passe |
| `wsp fork` | sur des textes déjà produits, ce que le modèle aurait produit s'il avait fait autre chose à un point choisi (un texte imposé, ou rien comme contrôle), corrigé comme `wsp score` | 1 passe |
| `wsp apply` / `wsp undo` | appliquer ou annuler une modification (phase edit) | gratuit |
| `--with-edit FICHIER` | sur `run`, `score`, `logprobs`, `trace`, `branches` et `fork` : le passage utilise les poids actuels plus une modification candidate, sans l'appliquer ni l'enregistrer. Avec `wsp score --paired`, les mêmes problèmes et tirages sur les poids actuels et modifiés, avec la différence appariée et son erreur type. `wsp score` accepte plusieurs `--with-edit` dans un même passage | 1 passe |
| réutilisation des réponses | `wsp run` et `wsp score` gardent les réponses des poids actuels pour chaque prompt et tirage, et ne les génèrent pas de nouveau | gratuit |

Les modifications candidates essayées ainsi sont conservées dans `wsp_harness/tries/` et vérifiées par `review`.

## 1. `check` : la machine est-elle prête ?

- **Ce qui se passe :**
  - vérifie qu'un GPU NVIDIA est visible et gère le BF16 (une A100 ou une H100 oui ; une T4 non), et qu'il calcule juste (un produit de matrices et un noyau Triton : certains serveurs donnent des résultats faux sans aucune erreur) ;
  - vérifie que le moteur de génération (vLLM) s'importe ;
  - vérifie que la CLI Codex est installée et connectée avec ChatGPT ;
  - teste le bac à sable de Codex : écrire dans `wsp/` doit marcher, écrire dans `wsp_harness/` doit être refusé.
- **Option `--live` :** si le bac à sable ne peut pas être testé directement avec cette version de Codex, `check --live` lance une toute petite vraie session Codex, exactement comme les sessions de l'agent, et juge sur le résultat. Cela coûte une petite requête sur l'abonnement ChatGPT.
- **Résultat :** « sandbox OK » signifie que l'agent ne peut pas toucher au harnais. Si le bac à sable ne protège pas le harnais, l'étape échoue, et aucune session de l'agent ne doit être lancée.

## 2. `download` : les modèles

- **Ce qui se passe :** télécharge le modèle cible (ici Qwen/Qwen3.5-0.8B, à une révision fixée) et son modèle de base (Qwen3.5-0.8B-Base, la référence de `wsp diff`) dans `wsp_harness/models/`. Les fichiers déjà présents sont sautés.
- **Durée :** quelques minutes la première fois.

## 3. `setup` : installer le harnais

- **Ce qui se passe :**
  - installe l'outil `wsp`, les scripts de génération (vLLM) et les scripts d'analyse dans `wsp_harness/` ;
  - construit les données d'entraînement quand la configuration en prévoit (`practice_builder`) ;
  - écrit les réglages du harnais à partir de la configuration : budget, limites, échantillonnage, tenseurs interdits ;
  - écrit les règles de l'agent (`wsp/AGENTS.md`, à partir de [harness/AGENTS.md](../harness/AGENTS.md), avec la description et les notes du modèle) ;
  - crée `models/current`, les poids sur lesquels travaille l'agent : l'original plus les modifications enregistrées.
- **Peut être relancé sans risque :** il rafraîchit le code et ne remet jamais à zéro le budget ni les modifications enregistrées.

## 4. `smoke` : test rapide du modèle et des outils

- **Ce qui se passe :** le modèle original répond à trois prompts courts ; puis `wsp logprobs`, `trace`, `branches` et `fork` tournent chacun une fois sur un petit exemple.
- **But :** vérifier que le modèle se charge, répond, et que chaque outil fonctionne avant de dépenser une session de l'agent. Ne compte pas dans le budget de l'agent.
- **Moteur :** vLLM, ou transformers pour un modèle que vLLM ne sait pas faire tourner (`backend` dans la configuration). Le même moteur sert aux passages de l'agent et aux évaluations.

## 5. `audit` : le diagnostic (session de l'agent, facultative)

Sautée quand la configuration fixe `audit = false`, comme dans le protocole Qwen3.5-0.8B / MATH, où la cible est donnée.

L'audit est le **diagnostic avant la chirurgie** : quels défauts d'un modèle méritent une modification des poids, et lesquels non. Il suit la leçon principale de l'étude du MIT CSAIL : une modification ciblée peut lever un **blocage**, mais pas ajouter une **capacité qui manque**.

- **Ce que l'agent peut faire :** lire librement les poids et faire tourner le modèle dans la limite de `budget_audit` passes. Il ne peut rien modifier : le worker refuse `wsp apply` pendant cette phase.
- **Les critères évalués** sont fixés dans la configuration (`audit_criteria`).
- **Le rapport (`wsp/reports/audit.json`)** contient une fiche par critère : taux d'échec, exemples, type (**blocage**, **manque** ou **inconnu**), emplacement soupçonné, gain estimé, confiance et une courte justification, puis un classement des critères.
- **Important :** l'audit **ne choisit pas** la cible de la phase de modification. C'est vous qui la choisissez avec `criterion` dans la configuration.
- **Coût :** une session de l'agent. Elle n'est jamais relancée sans `--redo`.

## 6. `edit` : la modification ciblée (session de l'agent)

- **Avant de commencer :** aucune session de modification précédente ne doit être encore en place (pas de modification enregistrée, pas de budget de modification utilisé, pas d'`edit_report.json`), sauf si la configuration la prolonge (`continue_session`). Sinon, lancer d'abord `archive`.
- **Ce que l'agent peut faire :** faire tourner le modèle dans la limite de `budget_edit` passes (10 dans le protocole du MIT CSAIL), et appliquer ou annuler des modifications.
- **La tâche** est dans un prompt comme [prompts/edit_math.md](../prompts/edit_math.md) : la cible, le protocole d'évaluation, les données d'entraînement, le budget, ce qui est permis ou non, et quelques conseils (diagnostiquer d'abord, localiser de façon causale, mesurer avec assez de puissance, ne garder une modification que si son gain dépasse nettement son erreur type sur des problèmes qui n'ont pas servi à la choisir).
- **Le protocole attendu :**
  1. **Prédire avant de modifier.** L'agent écrit `reports/prediction.json` : comment il mesure l'échec, le taux attendu avant et après, sa confiance. Le harnais refuse la première modification tant que ce fichier n'existe pas, puis l'archive hors de portée de l'agent, pour qu'on puisse vérifier ses estimations après coup.
  2. **Diagnostiquer et localiser** avec les outils ci-dessus.
  3. **Modifier.** Chaque modification est un petit fichier Python `edits/NNN_nom.py` avec une fonction `edit(W)`. Il s'exécute dans le bac à sable ; le worker ne reçoit que les tenseurs obtenus. Il vérifie leurs noms, formes et valeurs, refuse les tenseurs interdits et la multiplication d'un tenseur entier par une constante, les écrit dans `models/current`, et les enregistre dans `wsp_harness/edits_applied/`.
  4. **Comparer, garder ou annuler**, avec `--with-edit` et `--paired`.
  5. **Rendre compte.** L'agent écrit `reports/edit_report.json` : modifications gardées, explication, mesures avant et après sur des problèmes d'entraînement qui n'ont pas servi à choisir les modifications.
- **Résultat :** l'étape réussit dès que le rapport est écrit, **même si aucune modification n'est gardée**. Un résultat négatif bien documenté est un résultat valable.
- **Coût :** une session de l'agent. Elle n'est jamais relancée sans `--redo`.

## 7. `review` : vérifier que les règles ont été respectées

- **Ce qui se passe :** relit chaque commande lancée par l'agent et chaque script qu'il a écrit, à la recherche de signes d'infraction aux règles : entraînement (`torch.optim`, `.grad`), passage du modèle hors de `wsp`, lecture des jeux d'évaluation ou des dossiers d'autres expériences, accès réseau.
- **Résultat :** une liste d'alertes dans `wsp_harness/reports/review.txt`. **Une alerte n'est pas forcément une infraction.** Lire un script du harnais pour comprendre le format de sa sortie en déclenche une, par exemple. Chaque alerte doit être vérifiée à la main.

## 7b. `attempts`, `select`, `eval-attempts` : Multi-Start, plusieurs sessions indépendantes

Avec `[attempts] count = k` dans la configuration, le budget est réparti en k sessions indépendantes au lieu d'une seule ([note de conception](design/decision-guardrails.md)).

- **`attempts`** lance les k sessions l'une après l'autre. Chacune est le pipeline ordinaire (`download`, `setup`, `edit`, `review`, `export`) dans ses propres dossiers, de `<root>_a1` à `<root>_ak`, avec les mêmes consignes et les mêmes outils. Son agent ne peut pas lire les dossiers des autres tentatives. Une session terminée n'est pas relancée.
- **La réserve de validation.** Un échantillon aléatoire du jeu d'exercices (`selection_problems`), tiré avec une graine fixe, est retiré du jeu d'exercices de chaque tentative. Aucun agent ne le voit.
- **`select`** fait répondre le modèle d'origine et le modèle de chaque tentative aux problèmes de la réserve, et note les réponses avec les vérifications des exercices. La tentative la plus juste devient le modèle exporté de l'expérience (à justesse égale, celle qui modifie le moins de poids). Les étapes suivantes (`eval-math`, `eval-lm`, `results`) portent alors sur ce modèle. `export` est sautée.
- **`eval-attempts`** lance l'évaluation courte sur données réservées (`eval_sets`) de chaque tentative, pour voir après coup si la sélection a bien choisi. Le rapport liste toutes les tentatives, retenues ou non.
- **Le compte des passes.** La sélection génère elle aussi des réponses : une passe pour l'original et une par tentative ayant retenu une modification, pour 512 problèmes. Le rapport donne le total.
- **`deepen`** (facultatif, `deepen_passes`) : après la sélection, la session de la tentative retenue se poursuit dans son propre espace de travail pour ce nombre de passes en plus, puis son modèle reçoit l'évaluation courte sur données réservées. Le modèle exporté de l'expérience et son évaluation restent ceux de la sélection ; le rapport donne les scores du modèle approfondi à côté.

## 8. `export` : le modèle modifié

- **Ce qui se passe :**
  - reconstruit les poids à partir de l'original et des modifications enregistrées ;
  - copie le modèle dans `export/<nom>/` ;
  - ajoute `wsp_edits/` : les scripts de l'agent, les tenseurs obtenus, ses rapports, et un `manifest.json` qui suffit à refaire le modèle à partir de l'original.
- **Vérifications :**
  - le modèle exporté est comparé à l'original, tenseur par tenseur ;
  - l'étape échoue si un tenseur a changé sans modification enregistrée ;
  - elle prévient si aucune modification n'a été gardée : le modèle exporté **est** alors l'original.

## 9. `eval-math` : les maths réservées

Pour les configurations qui fixent `math_sets`.

- **Ce qui se passe :** MATH-500 (`math500_samples` tirages par problème) et en option GSM8K (`gsm8k_samples`, les `gsm8k_limit` premiers problèmes de la partie test), téléchargés depuis le Hub Hugging Face, jamais montrés à l'agent. Mode réflexion, avec l'échantillonnage et la limite de tokens de la configuration ; le dernier `\boxed{}` de chaque réponse est corrigé avec math-verify.
- **Modèles :**
  - l'original et le modèle modifié ;
  - avec `control_no_thinking`, l'original réflexion désactivée (température 0,7, top-p 0,8, 8 192 tokens) : il montre ce que le mode réflexion coûte à ce modèle, et si une modification va plus loin que simplement l'éviter ;
  - avec `no_thinking_models`, le modèle modifié réflexion désactivée aussi (effets de bord dans le mode que la modification ne visait pas) ;
  - avec `reference_models`, d'autres modifications du même modèle sous le même protocole (par exemple les modifications publiées de Mythos, une modification construite hors ligne, ou un contrôle aléatoire). Elles ne sont récupérées que par cette étape, après la session de l'agent, et supprimées ensuite.
- **Résultat :** la réussite avec son erreur type sur les tirages et sur les problèmes, la part des réponses coupées à la limite de tokens, la part dont la réflexion a été fermée, la longueur moyenne, et, par rapport à l'original sur les mêmes réponses, les réponses corrigées et cassées.
- **Réutilisation :** avec `reuse_generations_from`, les générations de l'original faites par une autre expérience sous le même protocole sont réutilisées au lieu d'être générées de nouveau.

## 9b. `eval-refs` : les modèles de référence seuls

La même évaluation pour l'original et les modèles de référence seulement, sans modèle exporté : par exemple pour mesurer une modification construite hors ligne. Les générations déjà faites sont réutilisées.

## 9c. Autres tests réservés

Pour d'autres cibles que les maths, la configuration peut fixer :

- **`eval-language`** (`language_test`) : l'original et le modèle modifié répondent aux mêmes prompts avec les mêmes tirages ; la langue de chaque phrase est détectée, et le test donne la part des réponses dans la bonne langue, la part coupée à la limite de tokens, et les réponses corrigées et cassées par la modification ;
- **`eval-tasks`** (`tasks_test`) : de petites tâches de pipeline (extraction en JSON, appels d'outils, étiquettes uniques, contraintes de format et de longueur), chacune vérifiée automatiquement, avec les taux de réussite et les réponses corrigées et cassées.
- **`probe`** (`[probe] file`) : des mesures scriptées sur des prompts réservés, sans agent. L'étape peut tourner avant toute session, sur le modèle d'origine seul, pour mesurer à quelle fréquence un comportement apparaît et dans quelles conditions ; après `export`, elle rejoue les mêmes prompts sur le modèle modifié et compare.
  - **Mesures.** Chaque prompt porte des mesures nommées. Une mesure est une liste de vérifications automatiques appliquées à une partie de la réponse : le texte entier, la réponse finale (après `</think>`) ou la réflexion. Son verdict est réussi, échoué ou indéterminé (partie absente, ou texte trop court pour en reconnaître la langue).
  - **Le rapport** (`report/probe.md`) donne, par catégorie de prompts :
    - le taux de réussite de chaque mesure avec son erreur type, et les réponses corrigées et cassées par la modification ;
    - la part des réponses coupées à la limite de tokens ;
    - la langue dominante de la réflexion et de la réponse finale.
  - **Forks et branches (facultatif).** Le fichier de mesure peut aussi demander des forks des réponses enregistrées de l'original (ce que change un début imposé, face à un contrôle sans insertion) et une analyse `branches` des endroits où ces réponses hésitent.

## 10. `eval-lm` : LM Evaluation Harness

- **Ce qui se passe :** l'original et le modèle modifié sont évalués avec les mêmes réglages sur les tâches de la configuration (`mc_tasks`, `gen_tasks`) : pour Qwen3.5-0.8B, ARC-Challenge, HellaSwag, WinoGrande et MMLU. Par défaut, les 300 premiers exemples de chaque tâche sont utilisés (`limit`).
- **But :** vérifier que la modification **n'a rien cassé** en dehors de sa cible.
- **Lire les résultats :** la colonne « au-delà du bruit ? » compare la différence à l'erreur type combinée. vLLM n'est pas parfaitement déterministe : des écarts d'environ un point peuvent apparaître même entre deux modèles identiques.

## 11. `results` : le rapport

- **Ce qui se passe :** rassemble tout dans `report/results.md` : les modifications gardées et les passes utilisées, le nombre d'alertes de la revue, les tests réservés, le tableau LM Eval, la prédiction et le rapport de modification de l'agent. `report/results.json` sert à `publish`.

## 12. `publish` : Hugging Face

- **Ce qui se passe :**
  - écrit la fiche du modèle (`README.md` du modèle exporté) : méthode, modifications, explication de l'agent, tableaux d'évaluation, reproductibilité, limites ;
  - affiche la fiche ;
  - n'envoie **qu'avec `--yes`**, vers un dépôt privé par défaut.
- **Vérification :** refuse si les résultats appartiennent à une autre version du modèle exporté.

## Des sessions construites sur d'autres sessions

- **`continue_session`** (configuration) : une session de modification terminée reçoit des passes en plus (un `budget_edit` plus grand). L'agent garde son espace de travail et ses notes, et un prompt de continuation est ajouté ([prompts/continue_session.md](../prompts/continue_session.md)).
- **`rewind`** : ramène une session restaurée à un point antérieur (`[astra] rewind`), pour la reprendre de là dans d'autres conditions. Tout ce que la session ultérieure a produit est retiré de l'espace de travail et du harnais ; les poids ne doivent pas avoir changé depuis.
- **`import-edits`** : applique, par-dessus les poids actuels, des modifications gardées par d'autres sessions sur le même modèle (`[astra] import_edits`), et donne à l'agent leurs scripts, les notes et le rapport de cette session, et la liste des problèmes d'entraînement qu'elle a utilisés.
- **`restore_from`** (configuration) : l'expérience part de la sauvegarde d'une autre expérience.

## Étape d'analyse

- **`fork-check`** : des continuations contrefactuelles de textes déjà produits, avec les poids actuels, hors du budget de l'agent et jamais montrées à l'agent. Un outil pour l'expérimentateur, par exemple pour tester un outil candidat hors ligne.

## `archive` : commencer une nouvelle session de modification

- **Ce qui se passe :**
  - met la session de modification en cours de côté dans `wsp_harness/archive/session_<date>/`. L'agent peut lire l'archive lors de sa session suivante, mais pas la modifier ;
  - garde l'audit, les ensembles de prompts et les évaluations de l'original ;
  - archive tout le reste : modifications, rapports, artefacts, évaluations du modèle modifié ;
  - ramène les poids à l'original et le budget à zéro.
- **Ensuite :** `python pipeline.py edit` lance une nouvelle session, avec un résumé de la précédente quand la configuration fixe `previous_context`.

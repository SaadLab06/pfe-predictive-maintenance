# Guide d'Installation — Dashboard Grafana

Ce guide explique comment configurer InfluxDB Cloud + Grafana Cloud pour visualiser les donnees de maintenance predictive.

**Temps estime : ~15 minutes**

---

## Etape 1 : Creer un compte InfluxDB Cloud

1. Aller sur https://cloud2.influxdata.com/signup
2. Creer un compte gratuit (Free Plan — 30 jours)
3. Choisir la region la plus proche (ex: `EU Frankfurt` ou `US East`)
4. Une fois connecte, noter votre **URL** (visible dans la barre d'adresse, ex: `https://eu-central-1-1.aws.cloud2.influxdata.com`)

## Etape 2 : Creer un bucket

1. Menu gauche → **Load Data** → **Buckets**
2. Cliquer **Create Bucket**
3. Nom : `sensor_data`
4. Retention : `30 days` (suffisant pour le PFE)
5. Cliquer **Create**

## Etape 3 : Generer un token API

1. Menu gauche → **Load Data** → **API Tokens**
2. Cliquer **Generate API Token** → **All Access API Token**
3. Nom : `pfe-loader`
4. Cliquer **Save**
5. **COPIER LE TOKEN** immediatement (il ne sera plus visible apres)

## Etape 4 : Configurer le fichier .env

```bash
cd training
cp .env.example .env
```

Editer `.env` avec vos valeurs :

```
INFLUX_URL=https://eu-central-1-1.aws.cloud2.influxdata.com
INFLUX_ORG=votre-email@example.com
INFLUX_BUCKET=sensor_data
INFLUX_TOKEN=votre-token-copie-ici
```

> **Note :** L'organisation (`INFLUX_ORG`) est generalement votre adresse email.

## Etape 5 : Charger les donnees

```bash
cd training
pip install influxdb-client
python influx_loader.py
```

Sortie attendue :
```
============================================================
  InfluxDB Loader — Predictive Maintenance PFE
============================================================

Connecting to https://...
  Connected! Status: pass

Loading ML model...
  Isolation Forest loaded.

[1/2] Writing vibration features + predictions...
  Processing 5250 vibration samples...
    500/5250 (10%)
    1000/5250 (19%)
    ...
  Done: 5250 vibration points written.

[2/2] Writing reliability metrics...
  Reliability metrics written: MTBF=...h, Availability=...%

============================================================
  All data loaded successfully!
============================================================
```

## Etape 6 : Creer un compte Grafana Cloud

1. Aller sur https://grafana.com/auth/sign-up/create-user
2. Creer un compte gratuit (Free tier — 3 dashboards)
3. Une fois connecte, ouvrir votre instance Grafana

## Etape 7 : Ajouter la source de donnees InfluxDB

1. Menu gauche → **Connections** → **Data sources**
2. Cliquer **Add data source**
3. Chercher **InfluxDB**
4. Configurer :
   - **Query Language** : `Flux`
   - **URL** : votre URL InfluxDB (ex: `https://eu-central-1-1.aws.cloud2.influxdata.com`)
   - **Organization** : votre org (email)
   - **Token** : votre API token
   - **Default Bucket** : `sensor_data`
5. Cliquer **Save & Test** — doit afficher "datasource is working"

## Etape 8 : Importer le dashboard

1. Menu gauche → **Dashboards** → **New** → **Import**
2. Cliquer **Upload dashboard JSON file**
3. Selectionner le fichier `training/grafana_dashboard.json`
4. Dans le menu deroulant **InfluxDB**, selectionner la source creee a l'etape 7
5. Cliquer **Import**

## Resultat

Vous devriez voir le dashboard avec :

| Ligne | Panneaux |
|---|---|
| 1 | Score de sante (jauge), Anomalies detectees, Statut maintenance |
| 2 | RMS & Energie (serie temporelle), Acceleration de crete X/Y/Z |
| 3 | Frequence dominante, Kurtosis X/Y/Z |
| 4 | MTBF, MTTR, Disponibilite, Weibull Beta |

> **Astuce :** Si les panneaux sont vides, verifier que le selecteur de temps (en haut a droite) est sur **Last 12 hours**.

---

## Depannage

| Probleme | Solution |
|---|---|
| "datasource is working" mais panneaux vides | Verifier le nom du bucket dans les variables du dashboard |
| Erreur de connexion InfluxDB | Verifier URL, token, et org dans `.env` |
| `influx_loader.py` echoue | Verifier que `.env` existe et contient les bonnes valeurs |
| Grafana demande un plan payant | Le free tier permet 3 dashboards — suffisant pour le PFE |

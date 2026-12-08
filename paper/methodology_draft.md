# Final Research Design and Methodology

## Multimodal Deep Learning-Based AQI Estimation and Forecasting Using Photographs, Meteorological and Satellite Data: A Case Study of Selected Locations in Kathmandu Valley, Nepal

**Research type:** Quantitative, experimental, multimodal deep learning\
**Study area:** Selected locations in Kathmandu Valley, Nepal\
**Image collection:** Smartphone photographs and fixed cameras\
**Collection interval:** Every 30 minutes\
**Inputs:** Photographs, meteorological data, satellite-derived data,
and historical air-quality measurements where available\
**Outputs:** Numerical AQI and AQI category\
**Tasks:** Current AQI estimation and short-term future AQI forecasting

------------------------------------------------------------------------

> **Project adaptations (updated 2026-12-08).** This draft is our working
> methodology. Where it differs from the project's decisions, the
> decisions win. **The data-collection plan is now
> `docs/data_collection.md`** (`log.md` D22), and much of this draft's
> data section is superseded. A full rewrite of §2 and §3 is pending.
>
> **Changed on 2026-12-08 (D22, D23):**
>
> - **Title and study area are now wrong.** Data covers **all of Nepal**
>   within 5 km of a station, not selected locations in the Kathmandu
>   Valley. The Valley remains the focus subset and must be reportable
>   on its own. The title needs rewording before submission.
> - **Training images come from Mapillary**, street-level, across Nepal,
>   2017–present (D22, reversing D3). "Smartphone photographs and fixed
>   cameras / every 30 minutes" describes a rig that **was never built
>   and will not be** (D15 retired). Our own data is now a small set of
>   handheld iPhone photos at Imadol, kept as the phone-native test
>   subset.
> - **Forecasting is OUT of scope for paper 1** (revises D10). §1.2,
>   §1.3, RQ4, H5 and every forecasting horizon are deferred to a later
>   paper. Paper 1 is estimation only.
> - **Satellite AOD is deferred** (revises D13): not fetched, so RQ3 and
>   the satellite branch are out of paper 1. The schema keeps its
>   columns so it can return without a rebuild. §7–8's third branch and
>   the satellite-only baseline are not run.
> - **Label tiers are A / B / C / L** (D23), and they are **not** the
>   old A–D letters: tier A now means an official station within 2 km,
>   not a co-located sensor. An unverified station can only reach tier
>   L, and none is verified yet.
> - **Splits:** leave-one-city-out is now the headline generalisation
>   test, which §9.1 could not offer before (revises D17). A contiguous
>   held-out month is kept as well as the hashed date split.
> - **`label_group` = sequence + hour is the sample size.** Photo counts
>   overstate it by orders of magnitude and must not be reported as n.
> - **New limitation to write up:** Mapillary is largely
>   dashcam-through-windscreen, while the research question is about
>   ordinary photos. The glass-free subset and the iPhone photos are the
>   only direct evidence. Report their size honestly.
>
> **Still true from 2026-12-01 (D9–D12):**
>
> - **Primary target is PM2.5 in µg/m³.** The PM2.5 AQI sub-index and the
>   category are derived from it. We never call a sub-hourly value an
>   official AQI. Nepal's official AQI method is investigated first, and
>   US EPA is used only if we can justify it (still unverified, D18).
> - **The main model is photo + weather.**
> - **AQI category** is derived from the predicted value using the
>   breakpoints. The separate classification head (§7.1–7.2) is tested as
>   an experiment.
> - **Repo structure:** see the repository layout, not §10.1.

------------------------------------------------------------------------

## 1. Research Scope and Overview

This research proposes a multimodal deep learning framework for
estimating and forecasting the Air Quality Index (AQI) at selected
locations within Kathmandu Valley. The framework integrates three
complementary sources of environmental information:

1.  **Photographic observations:** Visual characteristics such as haze,
    visibility, contrast, and sky appearance.
2.  **Meteorological observations:** Temperature, relative humidity,
    wind speed and direction, precipitation, atmospheric pressure, cloud
    cover, and boundary-layer height.
3.  **Satellite-derived observations:** Aerosol Optical Depth (AOD),
    quality indicators, and other suitable atmospheric variables.

The study will investigate two related but distinct tasks:

### 1.1 Current AQI estimation

Estimate AQI at the time an image is captured using the photograph and
environmental information available at that time.

$$\hat{AQI}_{t}=f(I_t,W_t,S_t)$$

Where:

-   $I_t$ represents the photograph at time (t).
-   $W_t$ represents meteorological information available at time (t).
-   $S_t$ represents the latest valid satellite information available at
    time (t).
-   $\hat{AQI}_t$ represents the estimated AQI.

### 1.2 Future AQI forecasting

Predict AQI at a future time using historical observations available at
the prediction origin.

$$\hat{AQI}_{t+h}=g(X_{t-L:t},h)$$

Where:

-   $h$ is the forecasting horizon.
-   $L$ is the historical input-window length.
-   $X_{t-L:t}$ contains only observations available up to time (t).

Suggested forecasting horizons are 30 minutes, 1 hour, and 3 hours.

These two tasks should be evaluated separately because current
estimation and future forecasting have different input requirements and
data-leakage risks.

------------------------------------------------------------------------

## 2. Study Area and Sampling Locations

The research will focus on selected locations representing different
urban, residential, traffic-dominated, and peripheral environments
within Kathmandu Valley.

Potential sampling locations include:

  Location           Environmental characteristics to investigate
  ------------------ ------------------------------------------------
  Swayambhu          Elevated viewpoint and valley visibility
  Ratnapark          Dense urban and traffic environment
  Patan / Pulchowk   Urban and residential environment
  Bhaktapur          Eastern valley urban and peripheral conditions
  Kirtipur           Elevated and residential conditions
  Koteshwor          Road traffic and urban activity

These are proposed sampling sites, not confirmed camera or
monitoring-station locations. Final selection should depend on:

-   Availability of reliable ground-monitoring data.
-   Camera installation permissions.
-   Safe mounting positions.
-   Proximity and spatial relationship to monitoring stations.
-   Feasibility of repeated smartphone image collection.
-   Representation of different environmental conditions.

A practical initial design is to begin with three camera locations and
expand after the collection and synchronization pipeline has been
tested.

A photograph from one location must not automatically be treated as
representative of the entire valley. Each observation should have a
clearly defined geographical reference.

------------------------------------------------------------------------

## 3. Research Questions and Hypotheses

### 3.1 Research questions

  -----------------------------------------------------------------------
  ID                                  Research question
  ----------------------------------- -----------------------------------
  RQ1                                 How accurately can photographs
                                      estimate current AQI?

  RQ2                                 Does integrating meteorological
                                      data improve image-based AQI
                                      estimation?

  RQ3                                 Does satellite information improve
                                      the model's performance?

  RQ4                                 Does multimodal fusion outperform
                                      individual input modalities?

  RQ5                                 Can historical multimodal
                                      observations forecast AQI 30
                                      minutes to 3 hours ahead?

  RQ6                                 How well does the model generalize
                                      to locations not used during
                                      training?
  -----------------------------------------------------------------------

### 3.2 Proposed hypotheses

-   **H1:** A photograph-based deep learning model can learn visual
    features associated with measured air-quality conditions.
-   **H2:** Adding meteorological information improves image-based
    current AQI estimation.
-   **H3:** Satellite-derived atmospheric information provides
    additional predictive value.
-   **H4:** Multimodal feature fusion outperforms single-modality
    models.
-   **H5:** Temporal information improves future AQI forecasting.

These are hypotheses to be tested experimentally, not established
findings.

------------------------------------------------------------------------

## 4. Dataset Collection Methodology

The dataset is the most important component of this research. The
proposed dataset should synchronize photographs, weather observations,
satellite observations, and ground-truth air-quality measurements.

The fundamental dataset unit is:

> One observation = one photograph + corresponding weather information +
> latest valid satellite information + actual ground-based air-quality
> measurement.

### 4.1 Ground-truth air-quality measurements

The first source to investigate is the Government of Nepal's Department
of Environment and its Air Quality Monitoring System.

Useful starting points:

-   [Nepal Air Quality Monitoring
    Portal](https://pollution.gov.np/portal/)
-   [Department of Environment -- Air Quality
    Statistics](https://doenv.gov.np/category/air-quality-statistics/)

Potential monitoring locations to investigate include Ratnapark, TU
Kirtipur, Pulchowk, Bhaktapur, and Bhaisipati. Confirm current station
status, data availability, and measurement frequency before finalizing
the study sites.

Request or obtain the following information:

-   Timestamped PM2.5 concentrations.
-   PM10 concentrations.
-   NO2, SO2, CO, and O3, if available.
-   Station latitude and longitude.
-   Measurement units.
-   Data quality flags.
-   Missing-data information.
-   Available historical period.
-   Measurement and averaging methodology.

A target of 12 months of observations is a useful minimum planning goal;
18--24 months would be preferable if access and resources permit. The
final duration should be based on data availability and the research
schedule.

Where possible, obtain pollutant concentrations rather than only
published AQI values. This allows the research team to apply a
documented and consistent AQI calculation procedure.

### 4.2 Photograph collection

Photographs will be collected through a combination of smartphone
cameras and fixed-position cameras.

#### A. Smartphone photographs

Smartphones provide flexibility for collecting images from multiple
locations and viewpoints.

Recommended protocol:

1.  Photograph designated viewpoints at scheduled 30-minute intervals
    where practical.
2.  Record the exact capture timestamp.
3.  Record GPS coordinates and location ID.
4.  Avoid digital zoom.
5.  Keep camera direction and framing consistent at repeat visits.
6.  Preserve original photographs.
7.  Record device and camera metadata.
8.  Avoid filters, artificial enhancement, or edits that alter visual
    evidence.

#### B. Fixed-camera photographs

Fixed cameras provide consistent viewpoints and support automated
long-term collection.

Recommended protocol:

-   Begin with 3 fixed cameras if resources are limited.
-   Capture one image every 30 minutes.
-   Prefer a consistent resolution of at least 1080p where feasible.
-   Keep camera position, orientation, and settings consistent.
-   Disable optional image filters and enhancement features where
    possible.
-   Protect lenses from dust and rain.
-   Record camera replacement, maintenance, and configuration changes.
-   Avoid capturing identifiable people, private windows, or sensitive
    residential areas.

#### C. Collection volume

At a 30-minute interval, one continuously operating camera produces:

  Period           Images per camera
  -------------- -------------------
  Per day                         48
  Per week                       336
  30-day month                 1,440
  Per year                    17,520

Three continuously operating cameras would produce approximately 52,560
images per year. Six would produce approximately 105,120 images per
year.

These counts do not represent independent samples. Consecutive
photographs of the same scene can be highly correlated. Dataset quality
should also be evaluated by independent time periods, pollution
episodes, weather conditions, and locations.

### 4.3 Weather data collection

The initial recommended source is the [Open-Meteo Historical Weather
API](https://open-meteo.com/en/docs/historical-weather-api).

Potential variables include:

  -----------------------------------------------------------------------
  Variable                Unit / representation   Purpose
  ----------------------- ----------------------- -----------------------
  Temperature             °C                      Atmospheric conditions

  Relative humidity       \%                      Haze and
                                                  particle-related
                                                  atmospheric conditions

  Wind speed              m/s or km/h             Pollutant dispersion

  Wind direction          Degrees                 Potential pollutant
                                                  transport

  Precipitation           mm                      Wet removal of airborne
                                                  particles

  Surface pressure        hPa                     Atmospheric context

  Cloud cover             \%                      Image and satellite
                                                  interpretation

  Boundary-layer height   m                       Vertical mixing and
                                                  dispersion
  -----------------------------------------------------------------------

Document the weather product used, its spatial resolution, temporal
resolution, and data provenance. Reanalysis data and station
observations are not interchangeable.

The image collection interval is 30 minutes, while the selected
historical weather product may provide hourly observations. Match each
image to the appropriate weather observation. If interpolation is used
to create half-hour values, document the method and do not describe
interpolated values as independently measured observations.

For future forecasting, use weather forecasts that were available at the
forecast origin. Do not use subsequently observed weather.

### 4.4 Satellite data collection

The recommended starting product is NASA MODIS MAIAC MCD19A2 Version
6.1.

Resources:

-   [NASA MAIAC
    documentation](https://ladsweb.modaps.eosdis.nasa.gov/missions-and-measurements/science-domain/maiac/)
-   [NASA Earthdata](https://www.earthdata.nasa.gov/)

Potential variables include:

-   Aerosol Optical Depth at 0.47 μm.
-   Aerosol Optical Depth at 0.55 μm.
-   AOD uncertainty.
-   Quality assurance information.
-   Cloud and retrieval quality indicators.
-   Satellite acquisition time.
-   Age of the satellite observation at the prediction time.

MAIAC provides daily satellite observations at approximately 1 km
spatial resolution, not a new valid observation every 30 minutes. Clouds
and retrieval quality may also prevent usable observations.

Therefore:

1.  Associate each valid satellite observation with the relevant study
    location or pixel.
2.  Retain acquisition time and quality information.
3.  Calculate the age of the observation at each prediction origin.
4.  Use the latest valid observation available at that time.
5.  Mark unavailable or invalid satellite values as missing.
6.  Do not create artificial half-hour satellite measurements through
    interpolation.

AOD is not equivalent to ground-level PM2.5. It represents
aerosol-related optical information through the atmospheric column. Its
relationship with surface particulate concentration can vary with
humidity, vertical aerosol distribution, and other atmospheric
conditions.

Sentinel-5P/TROPOMI may be investigated later as an additional source,
but the initial project should keep the satellite component manageable.

------------------------------------------------------------------------

## 5. Dataset Synchronization and Master Dataset

The datasets should be stored separately and joined through reliable
identifiers, timestamps, and spatial relationships.

A relational data structure is preferable to storing all information in
one large CSV.

### 5.1 Image metadata table

  Field           Description
  --------------- -------------------------
  image_id        Unique image identifier
  image_path      Image storage path
  location_id     Camera location
  timestamp       Capture time
  latitude        Latitude
  longitude       Longitude
  camera_id       Device identifier
  image_quality   Quality assessment

### 5.2 Environmental data table

  Field                   Description
  ----------------------- --------------------------------
  observation_id          Unique identifier
  timestamp               Observation time
  location_id             Location
  temperature             Temperature
  humidity                Relative humidity
  wind_speed              Wind speed
  wind_direction          Wind direction
  precipitation           Rainfall
  boundary_layer_height   Atmospheric mixing information

### 5.3 Satellite data table

  Field              Description
  ------------------ ----------------------------
  satellite_id       Unique identifier
  acquisition_time   Satellite observation time
  location_id        Spatial reference
  aod_047            AOD at 0.47 μm
  aod_055            AOD at 0.55 μm
  aod_qa             Quality information
  observation_age    Age at prediction time

### 5.4 Ground-truth table

  Field            Description
  ---------------- -----------------------------------------
  measurement_id   Unique identifier
  station_id       Monitoring station
  timestamp        Measurement time
  pm25             PM2.5 concentration
  pm10             PM10 concentration
  no2              NO2 concentration
  o3               O3 concentration
  measured_aqi     Official or consistently calculated AQI
  quality_flag     Data validity

### 5.5 Synchronization rules

-   Convert timestamps to a consistent time zone and retain the original
    source timestamp.
-   Document temporal matching tolerances.
-   Associate photographs with the nearest appropriate ground-monitoring
    station, while retaining the distance and station ID.
-   Do not assume a distant monitoring station measures the exact air
    quality at a camera site.
-   Retain the satellite acquisition time and observation age.
-   Record missing values rather than silently filling them.
-   Keep a traceable record of every joined observation.

If a camera location is not sufficiently represented by a nearby
monitoring station, treat that as a limitation or investigate a local
sensor rather than assigning an unsupported ground-truth label.

------------------------------------------------------------------------

## 6. AQI Label Generation and Target Definition

The research should distinguish pollutant concentration, AQI sub-index,
and overall AQI.

Maintain the following targets where data availability permits:

1.  PM2.5 concentration.
2.  PM2.5-derived AQI sub-index.
3.  Overall AQI based on the selected standard and available pollutant
    measurements.
4.  AQI category.

### 6.1 AQI standard

Investigate Nepal's official AQI methodology first. Obtain the
calculation rules, pollutant breakpoints, averaging periods, and
reporting conventions.

If a consistent official method cannot be obtained, an alternative such
as the US EPA AQI methodology may be considered, provided the research
explicitly states and justifies the selected standard.

Reference: [US EPA AQI basics](https://www.airnow.gov/aqi/aqi-basics/).

AQI calculations use pollutant-specific concentration averaging periods
and breakpoints. A single 30-minute PM2.5 reading should not
automatically be labelled as an official hourly or daily AQI.

If only PM2.5 is available, describe the target as a PM2.5-derived AQI
sub-index rather than comprehensive multi-pollutant AQI.

If multiple pollutant measurements are available, calculate overall AQI
according to the selected standard, including its applicable pollutant
averaging and data completeness requirements.

### 6.2 Two temporal targets

For current estimation:

$$Y_t = AQI_t$$

For future forecasting:

$$Y_{t+h}=AQI_{t+h}$$

Where $h$ represents 30 minutes, 1 hour, or 3 hours.

For forecasting, the future target must be calculated from valid future
ground-truth measurements. Future measurements must never be included
among the model's inputs.

------------------------------------------------------------------------

## 7. Proposed Model Architecture

The research will use a two-stage model design.

### 7.1 Stage A: Current AQI estimation

A multimodal feature-fusion model will combine separate feature
representations from photographs, weather data, and satellite data.

#### Image branch

-   Initial model: ResNet50 pretrained on ImageNet.
-   Alternative model: EfficientNet.
-   Input: Preprocessed photograph.
-   Output: Visual feature vector.

Potential visual features include haze, visibility, contrast, sky
appearance, and scene texture. These are indirect indicators, not direct
pollutant measurements.

#### Weather branch

A multilayer perceptron (MLP) will process normalized meteorological
variables.

Proposed initial structure:

-   Dense layer: 64 units.
-   Dense layer: 32 units.

#### Satellite branch

An MLP will process AOD values, quality indicators, observation age, and
other selected satellite-derived variables.

Proposed initial structure:

-   Dense layer: 64 units.
-   Dense layer: 32 units.

A CNN can be investigated later if the research uses satellite image
patches rather than extracted tabular satellite variables.

#### Feature fusion

The visual, weather, and satellite feature vectors will be concatenated
and passed through shared fully connected layers.

Proposed initial structure:

-   Concatenation.
-   Dense layer: 128 units.
-   Dense layer: 64 units.
-   Dropout for regularization.
-   Two prediction heads.

#### Output heads

**Regression head:**

-   One numerical output.
-   Linear activation.
-   Predicts numerical AQI or the explicitly defined AQI-derived target.

**Classification head:**

-   One output per AQI category.
-   Softmax activation.
-   Predicts category probabilities.

The proposed dimensions are starting configurations, not proven optimal
values. They should be tuned using validation data.

### 7.2 Multi-task training objective

The model can be trained using a combined loss:

$$L_{\text{total}} = \lambda_1 L_{\text{regression}} + \lambda_2 L_{\text{classification}}$$

Where:

-   $L_{\text{regression}}$ may use Huber loss or Mean Squared
    Error.
-   $L_{\text{classification}}$ may use categorical
    cross-entropy.
-   $\lambda_1$ and $\lambda_2$ control the relative
    contribution of the tasks.

Begin with documented initial weights and tune them using validation
experiments.

The classification head should be checked for consistency with the
selected AQI standard. An alternative experiment is to derive the
category directly from the numerical regression output using the
applicable breakpoints.

### 7.3 Stage B: Future AQI forecasting

A separate temporal model based on GRU or LSTM will learn patterns from
historical multimodal observations.

The model may use:

-   Historical image embeddings.
-   Historical weather observations.
-   Latest satellite information available at each historical time.
-   Historical PM2.5 and AQI measurements.
-   Time-of-day and seasonal features.

An initial historical input window of six hours is proposed. At
30-minute intervals, this represents 12 consecutive observations.

The model will produce predictions for:

-   30 minutes ahead.
-   1 hour ahead.
-   3 hours ahead.

Each horizon should have numerical AQI output and a corresponding
category.

Only data available at the prediction origin may be used. For example, a
forecast made at 9 AM cannot use an image, weather observation, or
satellite overpass that occurs after 9 AM.

A persistence baseline should also be implemented. It predicts that
future AQI will remain equal to the most recently observed AQI. The
proposed forecasting model should be compared against this simple
benchmark.

------------------------------------------------------------------------

## 8. Experimental Design

The experiments will determine whether each modality contributes useful
information.

### 8.1 Current AQI estimation experiments

  Experiment   Inputs                         Model
  ------------ ------------------------------ ---------------------
  A1           Images                         ResNet50
  A2           Weather                        XGBoost
  A3           Satellite                      XGBoost
  A4           Weather + satellite            XGBoost
  A5           Images + weather               Multimodal DNN
  A6           Images + satellite             Multimodal DNN
  A7           Images + weather + satellite   Full multimodal DNN

Where appropriate, use comparable training, validation, and test periods
across experiments.

### 8.2 Future forecasting experiments

  Experiment   Inputs                                  Model
  ------------ --------------------------------------- ----------------------
  B1           Historical AQI                          Persistence baseline
  B2           Historical AQI + weather                GRU
  B3           Historical AQI + image features         GRU
  B4           Historical AQI + weather + satellite    GRU
  B5           All three modalities + historical AQI   Multimodal GRU

### 8.3 Ablation studies

Remove one modality at a time from the full model.

  Model                Images   Weather   Satellite
  ------------------- -------- --------- -----------
  Full model            Yes       Yes        Yes
  Without images         No       Yes        Yes
  Without weather       Yes       No         Yes
  Without satellite     Yes       Yes        No

This will help establish whether the combined model benefits from each
data source.

------------------------------------------------------------------------

## 9. Data Splitting and Evaluation

### 9.1 Chronological data split

Use chronological splitting to preserve temporal order and reduce
leakage.

An initial proposed split is:

-   70% training.
-   15% validation.
-   15% testing.

For example, with 12 months of observations:

-   First 8.4 months: training.
-   Next 1.8 months: validation.
-   Final 1.8 months: testing.

All photographs and labels belonging to the same observation time must
remain in the same split. Avoid randomly splitting near-duplicate images
from the same camera and time period across training and testing.

For forecasting, ensure that input windows and target periods are
handled without future-information leakage across split boundaries.

### 9.2 Location-based generalization

Conduct an additional experiment in which one location is withheld from
training and used for testing. This investigates whether the model
generalizes to a location not represented during training.

Report this separately from the chronological test.

### 9.3 Regression metrics

  Metric   Purpose
  -------- ------------------------------------
  MAE      Average absolute prediction error
  RMSE     Penalizes larger prediction errors
  R²       Measures explained variation

### 9.4 Classification metrics

-   Accuracy.
-   Precision.
-   Recall.
-   Macro-F1 score.
-   Confusion matrix.

Macro-F1 is important if some AQI categories are much more common than
others. Pay particular attention to recall for unhealthy and hazardous
conditions.

### 9.5 Forecast metrics

Report results separately for each horizon:

  Horizon                   MAE             RMSE               R²
  ------------ ---------------- ---------------- ----------------
  30 minutes     To be measured   To be measured   To be measured
  1 hour         To be measured   To be measured   To be measured
  3 hours        To be measured   To be measured   To be measured

Do not combine all forecast horizons into one result that hides
performance differences.

------------------------------------------------------------------------

## 10. Technology Stack

  Task                    Suggested technology
  ----------------------- ---------------------------------
  Image collection        Smartphone and IP cameras
  Image processing        OpenCV
  Weather acquisition     Open-Meteo API
  Satellite acquisition   NASA Earthdata / MAIAC
  AQMS acquisition        Nepal Department of Environment
  Data processing         Pandas, NumPy
  Deep learning           PyTorch or TensorFlow
  Machine learning        Scikit-learn, XGBoost
  Geospatial processing   GeoPandas, Rasterio
  Visualization           Matplotlib
  Experiment tracking     MLflow or TensorBoard

Choose either PyTorch or TensorFlow for the main implementation rather
than attempting to develop the same complete system in both frameworks.

### 10.1 Suggested project structure

``` text
AQI_RESEARCH/
│
├── data/
│   ├── raw/
│   │   ├── images/
│   │   │   ├── fixed_camera/
│   │   │   └── smartphone/
│   │   ├── weather/
│   │   ├── satellite/
│   │   └── aqms/
│   │
│   ├── processed/
│   │   ├── image_embeddings/
│   │   ├── weather_features/
│   │   ├── satellite_features/
│   │   └── synchronized_data/
│   │
│   └── splits/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_image_analysis.ipynb
│   ├── 03_weather_analysis.ipynb
│   ├── 04_satellite_analysis.ipynb
│   ├── 05_data_fusion.ipynb
│   ├── 06_current_aqi_model.ipynb
│   └── 07_forecasting_model.ipynb
│
├── src/
│   ├── data_collection/
│   ├── preprocessing/
│   ├── feature_extraction/
│   ├── models/
│   └── evaluation/
│
├── models/
├── results/
└── documentation/
```

Keep original images separate from processed images. Maintain metadata
and versioned records of dataset changes.

------------------------------------------------------------------------

## 11. Expected Research Challenges and Mitigation

  -----------------------------------------------------------------------
  Challenge                           Proposed solution
  ----------------------------------- -----------------------------------
  Missing AQMS observations           Quality filtering and documented
                                      missing-data handling

  Limited satellite observations      Use latest available observation
                                      and observation-age features

  Fog mistaken for pollution          Include weather and humidity
                                      information; evaluate foggy
                                      conditions separately

  Different smartphone cameras        Record camera metadata and use
                                      controlled collection protocols

  Imbalanced AQI categories           Class weighting and appropriate
                                      evaluation

  Spatial differences                 Location-aware and
                                      location-held-out experiments

  Temporal data leakage               Chronological splitting and
                                      prediction-origin checks

  Different image viewpoints          Fixed camera protocols and location
                                      metadata

  Insufficient training data          Transfer learning and controlled
                                      augmentation

  AQMS station far from camera        Record distance and assess spatial
                                      representativeness
  -----------------------------------------------------------------------

A photograph may appear hazy because of humidity, fog, rain, lighting,
or actual particulate pollution. The model must not assume that every
hazy photograph indicates high AQI. Include different weather and
visibility conditions in collection and evaluation.

------------------------------------------------------------------------

## 12. Research Timeline

A nine-month initial implementation schedule is proposed, subject to
data access and equipment availability.

  -----------------------------------------------------------------------
  Period                              Activities
  ----------------------------------- -----------------------------------
  Month 1                             Literature review and research-gap
                                      identification

  Month 2                             AQMS data requests, site selection,
                                      permissions, and camera setup

  Months 3--4                         Photograph and environmental data
                                      collection

  Month 5                             Data synchronization,
                                      preprocessing, and AQI label
                                      generation

  Month 6                             Current AQI estimation experiments

  Month 7                             Future forecasting experiments

  Month 8                             Ablation studies, error analysis,
                                      and spatial generalization

  Month 9                             Results, discussion, and research
                                      paper preparation
  -----------------------------------------------------------------------

A 12--24-month dataset target may require collection beyond the initial
nine-month implementation period. Historical AQMS and weather data can
support preliminary experiments while the new image dataset grows.

------------------------------------------------------------------------

## 13. Expected Research Contributions

Potential contributions include:

1.  Development of a synchronized multimodal dataset combining
    photographs, meteorological observations, satellite-derived
    information, and ground-truth air-quality measurements for selected
    Kathmandu Valley locations.
2.  Investigation of image-based visual feature extraction for current
    AQI estimation.
3.  Development of a multimodal feature-fusion framework.
4.  Comparison of image-only, weather-based, satellite-based, and
    combined approaches.
5.  Development and evaluation of short-term AQI forecasting models.
6.  Investigation of model generalization across locations and
    environmental conditions.

The novelty of these contributions must be established through a
systematic literature review. They should be presented as research aims
until supported by experimental results.

------------------------------------------------------------------------

## 14. Academic-Style Methodology Draft

### 14.1 Research Design

This study proposes a multimodal deep learning framework for estimating
and forecasting the Air Quality Index (AQI) at selected locations within
Kathmandu Valley, Nepal. The proposed framework integrates three
complementary sources of environmental information: photographic
observations, meteorological variables, and satellite-derived
atmospheric measurements.

The research will adopt a quantitative experimental approach involving
dataset collection, preprocessing, multimodal feature extraction, model
development, and comparative performance evaluation. Two prediction
tasks will be investigated: current AQI estimation and short-term future
AQI forecasting.

### 14.2 Study Area and Data Collection

The study will focus on selected locations representing different urban,
residential, traffic-dominated, and peripheral environments within
Kathmandu Valley. Potential sampling locations include Ratnapark, TU
Kirtipur, Pulchowk, Bhaktapur, and other locations selected according to
monitoring-station availability and camera installation feasibility.

Photographic observations will be collected through a combination of
smartphone cameras and fixed-position cameras at intervals of 30
minutes. Each photograph will be associated with its capture timestamp,
geographical coordinates, camera identifier, and relevant image
metadata.

Ground-truth air-quality measurements will be obtained from available
government-operated air-quality monitoring stations. The collected
measurements will include PM2.5 and PM10 concentrations and additional
pollutant measurements where available.

Historical and contemporaneous meteorological observations will be
acquired through the Open-Meteo Historical Weather API. Variables will
include temperature, relative humidity, wind speed, wind direction,
precipitation, atmospheric pressure, cloud cover, and planetary boundary
layer height.

Satellite-derived atmospheric information will primarily be obtained
from NASA's MODIS MAIAC MCD19A2 product, particularly its Aerosol
Optical Depth (AOD) measurements and associated quality information.

### 14.3 Data Preprocessing and Synchronization

The collected datasets will undergo preprocessing before model
development. Photographs will be checked for corruption, inconsistent
resolution, excessive obstruction, and unsuitable image quality. Valid
images will be resized and normalized for deep learning-based feature
extraction.

Meteorological observations will be cleaned, standardized, and
synchronized with photographic timestamps. Satellite observations will
be spatially associated with the selected study locations, with
acquisition time, observation age, cloud conditions, and quality flags
retained.

Ground-based pollutant measurements will undergo quality filtering and
missing-data assessment. AQI labels will be calculated using a
consistently documented AQI standard and its applicable pollutant
averaging periods.

The resulting dataset will consist of synchronized observations
containing image features, meteorological variables, satellite-derived
features, and corresponding ground-truth air-quality targets.

### 14.4 Multimodal Feature Extraction

The proposed framework will employ separate feature extraction branches
for the three input modalities.

A pretrained convolutional neural network, initially ResNet50, will be
utilized to extract visual features from photographs. The meteorological
branch will employ a multilayer perceptron to learn relationships among
weather variables. The satellite branch will process aerosol optical
depth, atmospheric quality indicators, and other available
satellite-derived variables.

The extracted features will subsequently be integrated through
feature-level fusion using concatenation. The resulting combined feature
representation will be passed through shared fully connected layers to
learn relationships among the different environmental modalities.

### 14.5 Current AQI Estimation

A multitask learning architecture will be developed to perform numerical
AQI regression and AQI category classification simultaneously.

The regression branch will estimate a continuous numerical AQI value,
while the classification branch will assign the corresponding
air-quality category. The regression model will be trained using an
appropriate regression loss function, while the classification model
will employ categorical cross-entropy.

### 14.6 Future AQI Forecasting

A separate temporal forecasting architecture based on Gated Recurrent
Units (GRU) or Long Short-Term Memory (LSTM) networks will be developed
to capture temporal dependencies in historical multimodal observations.

The forecasting model will utilize sequential image embeddings,
historical meteorological observations, available satellite information,
and past air-quality measurements. A historical observation window of
six hours will initially be investigated.

The model will generate future AQI estimates for 30-minute, one-hour,
and three-hour forecasting horizons. Only information available at the
respective prediction origin will be used to prevent temporal data
leakage.

### 14.7 Model Training and Comparative Evaluation

The proposed multimodal models will be compared against individual
image-based, weather-based, satellite-based, and conventional machine
learning approaches. Experimental evaluation will include ablation
studies to investigate the individual contribution of each input
modality.

The dataset will be divided chronologically into training, validation,
and testing subsets to preserve temporal ordering and reduce data
leakage.

Regression performance will be evaluated using Mean Absolute Error
(MAE), Root Mean Squared Error (RMSE), and the coefficient of
determination (R²). Classification performance will be assessed using
accuracy, precision, recall, macro-F1 score, and confusion matrices.

Additional location-based evaluation will be conducted to investigate
the generalization capability of the proposed framework across different
geographical environments.

### 14.8 Expected Outcome

The study is expected to produce a multimodal framework capable of
estimating current AQI and forecasting short-term future AQI by
integrating photographic, meteorological, and satellite-derived
environmental information.

The comparative experiments will investigate whether multimodal feature
fusion provides improved estimation and forecasting performance compared
with individual data modalities. The research will also contribute an
integrated dataset and experimental methodology for investigating
image-based air-quality estimation in Kathmandu Valley.

------------------------------------------------------------------------

## 15. Immediate Action Plan

The first phase should focus on proving data feasibility before
developing the complete deep learning architecture.

### Deliverable 1: Literature review

Identify approximately 15--25 relevant research papers covering:

-   Image-based PM2.5 and AQI estimation.
-   Computer vision for air pollution.
-   Satellite-based PM2.5 estimation.
-   Multimodal environmental prediction.
-   Time-series AQI forecasting.

### Deliverable 2: Dataset feasibility study

-   Contact Nepal's Department of Environment.
-   Request historical AQMS measurements and metadata.
-   Check available temporal resolution and missing-data levels.
-   Select three initial camera locations.
-   Test Open-Meteo data retrieval.
-   Download a sample MAIAC satellite observation.
-   Verify that the data sources can be synchronized.

### Deliverable 3: Initial technical prototype

Build a small Python pipeline that synchronizes:

1.  One photograph.
2.  One weather observation.
3.  One valid satellite observation, if available.
4.  One ground-based AQMS measurement.

The prototype should preserve timestamps, coordinates, source
identifiers, quality flags, and missing-data information.

Do not begin with the complete deep learning model. First establish that
the data sources can be reliably synchronized and that the ground-truth
measurements are spatially and temporally appropriate.

------------------------------------------------------------------------

## 16. Key References and Data Resources

1.  Nepal Department of Environment -- [Air Quality Monitoring
    Portal](https://pollution.gov.np/portal/)
2.  Nepal Department of Environment -- [Air Quality
    Statistics](https://doenv.gov.np/category/air-quality-statistics/)
3.  Open-Meteo -- [Historical Weather
    API](https://open-meteo.com/en/docs/historical-weather-api)
4.  NASA -- [MAIAC
    Documentation](https://ladsweb.modaps.eosdis.nasa.gov/missions-and-measurements/science-domain/maiac/)
5.  NASA -- [Earthdata](https://www.earthdata.nasa.gov/)
6.  US EPA / AirNow -- [AQI
    Basics](https://www.airnow.gov/aqi/aqi-basics/)

The availability, temporal resolution, quality, access conditions, and
licensing of each dataset should be verified and documented before use.

------------------------------------------------------------------------

## 17. Important Methodological Limitations

-   Photographs do not directly measure PM2.5 or other pollutant
    concentrations. Visual features are indirect indicators.
-   AOD is not equivalent to ground-level PM2.5.
-   Satellite products may not provide observations at every 30-minute
    interval.
-   Ground-monitoring stations may not represent the exact air quality
    at a distant camera location.
-   AQI standards use pollutant-specific averaging periods; a 30-minute
    photograph does not automatically provide a valid official AQI
    label.
-   Current estimation and future forecasting must use different
    input/target alignment rules.
-   High image counts do not guarantee a large number of independent
    observations.
-   Model performance must be compared with simple baselines and tested
    across time and locations.

The research should report these limitations transparently and avoid
claiming operational AQI measurement capability unless independently
validated.

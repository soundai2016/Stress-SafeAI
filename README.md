# Ambient stress limits AI-mediated warnings against fraud

This repository contains the replication code and experimental design documents for the paper: *Ambient stress limits AI-mediated warnings against fraud*.

## 💻 Code Availability

The analysis code for this study is available on GitHub at: [https://github.com/soundai2016/Stress-SafeAI](https://github.com/soundai2016/Stress-SafeAI).

## 📂 Data Availability

De-identified administrative datasets and aggregated behavioural features necessary to replicate all main results are available to ensure reproducibility while protecting privacy. 

To replicate the analysis, please download the following CSV and JSON files and place them in the `01_Environmental_Analysis/data/` directory:

**Data Repository (DOI):** [https://doi.org/10.57967/hf/7878](https://doi.org/10.57967/hf/7878)

* **Meteorological Data:** * `Beijing_Meteorological_Observation_Data_199001_202412.csv`
* **Intervention Data:**
    * `Beijing_Anti_Fraud_Intervention_Data_202109_202302.csv`
* **Air Quality Data:** * `Beijing_Air_Pollution_Data_201405_202306.csv`
* **Subway Mobility Data:** * `Beijing_Subway_Mobility_201707_202512.json`
* **Dialogue Data:**
    * `Beijing_Anti_Fraud_Dialogue_Result_202201_202302.csv`

> **Access Note:** While de-identified administrative datasets and aggregated behavioural features are available to replicate main results, secure access to raw call recordings and personal identifiers remains restricted under privacy regulations. 

## 🗂️ Sourcecode Directory

The analysis is divided into four main directories corresponding to the paper's logical flow and methodology. 

### 1. Environmental Stress Analysis 
* **Directory:** `01_Environmental_Analysis`
* **Structure:**
    * `data/`: Place the downloaded datasets here.
    * `result/`: Output directory for analysis results.
* **Description:**
    * Analyzes 1.72M automated warning tasks initiated between September 2021 and February 2023.
    * Evaluates the non-linear relationship between baseline confirmed victimization and contemporaneous ambient conditions, including temperature, PM2.5, and a mobility-based crowding proxy.
    * Implements the instrumental-variable (IV) estimation leveraging a randomized dialing-persistence policy to identify the Local Average Treatment Effect (LATE) of dialogue completion.

### 2. Authority Cues & Field Test 
* **Directory:** `02_Authority_Cues_Experiment`
* **Structure:**
    * `data/`: Survey data for N=316 (Survey 1) and N=237 (Survey 2) participants.
    * `design/`: Design specifications and documentation.
    * `result/`: Output directory for experiment results.
* **Description:**
    * Contains the code for **Experiment 1**. 
    * Analyzes a 2x2 between-subjects design crossing dialect (standard Mandarin vs. regional dialect) and tone (friendly vs. unfriendly).
    * Evaluates opening-script variants manipulating concreteness and assertiveness to measure perceived "police schema fit".

### 3. Time Pressure Experiment 
* **Directory:** `03_Time_Pressure_Experiment`
* **Structure:**
    * `data/`: Experimental decision data for N=448 participants.
    * `design/`: Design specifications and documentation.
    * `result/`: Output directory for experiment results.
* **Description:**
    * Contains the code for **Experiment 2**.
    * Analyzes a 2x2 between-subjects design crossing time pressure (high pressure with a 15 s countdown vs. low pressure with no limit) and voice type (authority vs. generic).
    * Evaluates responses across 12 randomized scenarios to measure how time pressure increases perceived urgency and shifts choices toward riskier compliance.

### 4. Generate Figures & Submission
* **Directory:** `04_Generate_Figures_Submission`
* **Structure:**
    * `figures/`: Final generated manuscript figures.
    * `result/`: Aggregated data arrays and output tables.
* **Description:**
    * Generates the final figures and tables used in the manuscript submission.
    * Processes the in-call markers extracted from 745,669 valid two-speaker diarized audio recordings.
    * Compiles behavioral shifts including recipient response latencies, filler density, speech rate, and turn-taking behavior.

---

## 🚀 Getting Started

1.  Clone this repository from [https://github.com/soundai2016/Stress-SafeAI](https://github.com/soundai2016/Stress-SafeAI).
2.  Download the datasets from the DOI or Hugging Face links above.
3.  Navigate to the directory to run the analysis scripts for that specific section of the paper.

## 📝 Citation

If you use this code or data, please cite the original paper:

> Chen, X., Chang, L., Kang, G., Xie, Y., Cai, Y., Huang, Y., Shen, H., & Chen, Y. Ambient stress limits AI-mediated warnings against fraud.
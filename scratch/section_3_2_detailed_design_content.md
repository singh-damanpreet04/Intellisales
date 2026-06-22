# SECTION 3.2: DETAILED DESIGN - COMPREHENSIVE CONTENT

## 3.2 DETAILED DESIGN

The detailed design phase translates the conceptual specifications of the IntelliSales platform into concrete system flowcharts, class structures, process models, and deployment blueprints. This section presents a comprehensive mapping of the software design, structured to demonstrate how the architecture fulfills the three core objectives of the project:

1. **Sales Analytics and Business Insights**: Cleaning data, performing automated EDA, evaluating feature correlations, and displaying regression model leaderboards.
2. **Sales Forecasting**: Generating 6-period sales outlook projections with seasonal adjustments (SARIMA) and 95% confidence boundaries.
3. **Automated Report Generation**: Synthesizing executive narrative summaries, auditing figures via a regular expression grounding validator, and compiling PDF and DOCX files.

### 3.2.1 Selection and Rationalization of Design Diagrams

To maintain a clear and academically rigorous design document, the selection of diagrams was evaluated against their architectural utility:

**Included Diagrams:**
- **UML Class Diagram (Section 3.2.2)**: Added to represent the Object-Oriented design structure of the Python backend, showing class relationships, attributes, methods, and inheritance hierarchies.
- **System Architecture Diagram (Section 3.2.3)**: Added to show the structural components of the data and report compilation engine, illustrating the layered architecture from presentation to data persistence.
- **Level-0 DFD (Section 3.2.4) & Level-1 DFD (Section 3.2.5)**: Retained to define external boundaries and map process decomposition, showing data flow between external entities and internal processes.
- **Use Case Diagram (Section 3.2.6)**: Retained to map user roles to system features, defining the functional boundaries from the actor's perspective.
- **Activity Diagram (Section 3.2.7)**: Retained to show decision loops (caching, gating), modeling the control flow and decision logic of the system lifecycle.
- **Deployment Diagram (Section 3.2.8)**: Retained to show client-side deployment node configurations, demonstrating local execution and data privacy.
- **Sequence Diagram (Section 3.2.9)**: Added to show the chronological order of message passing between objects during a complete analysis workflow, providing temporal perspective on object interactions.
- **Communication Diagram (Section 3.2.10)**: Added to show the relationships between objects and the messages they exchange, emphasizing the structural organization of the system.

**Omitted Diagrams:**
- **Traditional database E-R Diagram**: Omitted because the application runs locally in a client-side environment using in-memory JSON payloads and memory caches (`st.session_state`), bypassing relational database layers entirely.
- **State Transition Diagram**: Omitted because the lifecycle states are comprehensively covered by the Activity Diagram, which provides superior visualization of decision logic and state transitions.
- **Component Diagram**: Omitted as the UML Class Diagram and System Architecture Diagram together provide sufficient component-level detail without redundancy.

---

### 3.2.2 UML Class Diagram

**Diagram Title:** Figure 3.1: UML Class Diagram of the IntelliSales Platform

**Purpose of Diagram:** To specify the Object-Oriented structure of the platform, showing the classes, their attributes, methods, and relationships including inheritance, association, and dependency.

**Components/Elements:**

**Data Processing Layer Classes:**
- `DataTypeDetector`: Responsible for analyzing dataset schema and detecting column types
  - Attributes: `dataset_types` (Dictionary), `normalization_rules` (List)
  - Methods: `detect_dataset_type()`, `analyze_schema()`, `_find_matching_columns()`, `_is_valid_date_column()`

- `DataPreprocessor`: Handles data cleaning and transformation
  - Attributes: `raw_data` (DataFrame), `cleaning_rules` (Dictionary)
  - Methods: `preprocess_dataset()`, `clean_data()`, `handle_missing_values()`, `remove_outliers()`, `_find_sales_column()`, `_find_price_column()`, `_find_quantity_column()`

**Analytics Layer Classes:**
- `AutomatedEDA`: Performs exploratory data analysis
  - Attributes: `target_column` (String), `correlation_threshold` (Float)
  - Methods: `perform_complete_eda()`, `compute_basic_stats()`, `analyze_correlations()`, `detect_outliers()`, `generate_key_insights()`

- `EnsembleModelTrainer`: Manages ML model training and evaluation
  - Attributes: `_estimators` (Dictionary), `_models_needing_scale` (Set), `LEAKAGE_COLUMNS` (List)
  - Methods: `train_all_models()`, `evaluate_model()`, `get_best_model()`, `get_feature_importance()`, `get_model_comparison_df()`, `_apply_leakage_rules()`

- `TimeSeriesForecaster`: Handles time series forecasting
  - Attributes: `forecast_periods` (Integer), `confidence_level` (Float)
  - Methods: `analyze_trends()`, `simple_forecast()`, `compare_forecast_models()`, `construct_time_index_from_year_month()`, `generate_month_insights()`, `generate_season_insights()`, `_calculate_forecast_metrics()`

**Natural Language Generation Layer Classes:**
- `TransformerPayloadBuilder`: Assembles analytical results into structured payloads
  - Attributes: `compression_ratio` (Float), `validation_rules` (Dictionary)
  - Methods: `build_payload()`, `compress_for_transformer()`, `validate_transformer_payload()`, `_extract_executive_kpis()`, `_format_findings()`

- `NLGReportGenerator`: Generates natural language reports
  - Attributes: `audit_mode` (Boolean), `template_library` (Dictionary)
  - Methods: `generate_full_report()`, `generate_executive_summary()`, `generate_insights_section()`, `_validate_numerical_grounding()`

- `TransformerReportGenerator`: Interfaces with external LLM providers
  - Attributes: `provider_config` (Dictionary), `grounding_validator` (Object)
  - Methods: `generate_narrative()`, `audit_numerical_grounding()`, `_call_openai_api()`, `_call_claude_api()`, `_call_gemini_api()`

**Export Layer Classes:**
- `PDFReportGenerator`: Compiles PDF reports using ReportLab
  - Attributes: `page_size` (Tuple), `margin_config` (Dictionary), `style_config` (Dictionary)
  - Methods: `generate_report()`, `_create_title_page()`, `_add_executive_summary()`, `_add_kpi_table()`, `_add_charts()`, `_format_tables()`

- `DocxReportGenerator`: Compiles Word documents using python-docx
  - Attributes: `document_styles` (Dictionary), `margin_config` (Dictionary)
  - Methods: `generate_report()`, `_create_header()`, `_add_executive_summary()`, `_add_kpi_table()`, `_format_tables()`

**Relationships:**
- **Association**: `DataTypeDetector` → `DataPreprocessor` (detector identifies schema, preprocessor uses it)
- **Association**: `DataPreprocessor` → `AutomatedEDA` (cleaned data feeds into EDA)
- **Association**: `DataPreprocessor` → `EnsembleModelTrainer` (cleaned data used for training)
- **Association**: `DataPreprocessor` → `TimeSeriesForecaster` (cleaned data used for forecasting)
- **Aggregation**: `EnsembleModelTrainer` contains multiple model instances
- **Dependency**: `TransformerPayloadBuilder` depends on outputs from EDA, ML, and Forecasting modules
- **Association**: `TransformerPayloadBuilder` → `TransformerReportGenerator` (payload feeds narrative generation)
- **Association**: `TransformerReportGenerator` → `PDFReportGenerator` (narrative compiled into PDF)
- **Association**: `TransformerReportGenerator` → `DocxReportGenerator` (narrative compiled into DOCX)

**Detailed Explanation:**
The UML Class Diagram maps the object models of the platform following strict Object-Oriented principles. Data processing begins with schema validation (`DataTypeDetector`) which identifies column types and dataset structure. The `DataPreprocessor` then ingests this schema information to clean the raw data, handling missing values, removing outliers using IQR boundaries, and ensuring data quality.

The cleaned data is shared with three parallel analytical modules: `AutomatedEDA` for statistical analysis and correlation studies, `EnsembleModelTrainer` for machine learning model training, and `TimeSeriesForecaster` for time series projections. These modules operate independently but share the same preprocessed dataset, demonstrating loose coupling and high cohesion.

The `TransformerPayloadBuilder` aggregates outputs from all analytical modules into a unified JSON payload structure. This payload is then processed by the `TransformerReportGenerator` which interfaces with external LLM providers (OpenAI, Claude, Gemini) to generate executive narratives. A numerical grounding validator ensures all numbers in the generated text match the source data exactly.

Finally, the validated narrative and payload are passed to the export layer classes (`PDFReportGenerator` and `DocxReportGenerator`) which compile the final documents in their respective formats. Both export classes implement the same interface pattern, ensuring consistent behavior while using different backend libraries.

**Justification for using the diagram in IntelliSales:**
The UML Class Diagram is essential for demonstrating the Object-Oriented design approach mandated in Section 3.1. It shows how the three core objectives (preprocessing, forecasting, and exporting) are isolated into independent classes for easy testing, maintenance, and scalability. The diagram clearly illustrates the separation of concerns, with each class having a single, well-defined responsibility following the Single Responsibility Principle.

---

### 3.2.3 Detailed System Architecture Diagram

**Diagram Title:** Figure 3.2: System Architecture and Data Processing Pipeline

**Purpose of Diagram:** To show the structural components of the IntelliSales system, from the initial CSV ingestion to the final dashboard and compiled document downloads, illustrating the layered architecture pattern.

**Components/Elements:**

**Layer 1: Presentation Layer (User Interface)**
- **Streamlit Web Dashboard**: Main user interface container
- **CSV/XLS Ingestion Widget**: File upload component supporting drag-and-drop
- **Target & Currency Configurations**: Sidebar controls for parameter selection
- **Interactive Visualization Panels**: Tab-based layout for different analysis views
- **Executive Report Center**: Dedicated section for narrative generation and document export

**Layer 2: State Control Layer (Cache Management)**
- **MD5 Hash Calculator**: Computes file fingerprint for cache invalidation
- **Configuration Fingerprint Builder**: Combines file hash with user selections
- **Cache Invalidation Engine**: Compares fingerprints and triggers cache clearing
- **Session State Memory Buffer (`st.session_state`)**: Stores intermediate results
- **Cache Hit/Miss Decision Logic**: Determines whether to re-run pipeline or load from cache

**Layer 3: Analytical Core Layer (Processing Engines)**
- **Data Preprocessing & Cleaning Module**: Handles data quality operations
  - Schema validation and type detection
  - Missing value imputation (median/mode)
  - Outlier detection and removal (IQR method)
  - Duplicate record filtering
- **Automated EDA Module**: Statistical analysis engine
  - Basic statistics computation (mean, median, std, min, max)
  - Correlation matrix generation
  - Distribution analysis
  - Key insight generation
- **ML Ensemble Module**: Machine learning training engine
  - Model initialization (Ridge, Linear Regression, Random Forest, XGBoost, CatBoost)
  - Chronological train-test split
  - Walk-forward cross-validation
  - Model evaluation (R², RMSE, MAE)
  - Feature importance calculation
  - Adaptive model gating (skips Gradient Boosting on large datasets)
- **TimeSeries SARIMA Forecasting Module**: Time series projection engine
  - Date column detection and parsing
  - Time index construction (from year/month if needed)
  - Seasonal decomposition
  - SARIMA model fitting
  - Multi-period forecasting (6 periods default)
  - Confidence interval calculation (95%)
  - Forecast quality metrics (growth %, confidence score)

**Layer 4: Report Synthesis Layer (NLG & Document Export)**
- **Transformer Payload Builder**: Data aggregation and compression
  - Executive KPI extraction
  - Finding generation and formatting
  - JSON payload construction
  - Payload compression for LLM context limits
  - Payload validation
- **LLM Narrative Generator**: Natural language generation
  - Multi-provider support (OpenAI, Claude, Gemini, DeepSeek, Mock)
  - Prompt template application
  - API integration and error handling
  - Narrative text generation
- **Numerical Grounding Validator**: Fact-checking engine
  - Regular expression number extraction
  - Source payload number extraction
  - Matching and validation
  - Discrepancy flagging
  - Grounding score calculation
- **PDF Exporter (ReportLab Canvas)**: PDF compilation engine
  - Document layout management
  - Table formatting and styling
  - Chart embedding
  - Text flow and pagination
  - Font and margin configuration
- **Word Exporter (python-docx XML)**: DOCX compilation engine
  - Document structure creation
  - Table and paragraph formatting
  - Style application
  - Metadata management

**Layer 5: Data Persistence Layer**
- **Local File System**: Temporary storage for uploaded files and generated reports
- **Memory Buffers**: In-memory storage for DataFrames and intermediate results
- **Session State Cache**: Streamlit's session-based persistence mechanism

**Detailed Explanation:**
The system follows a strict layered architecture pattern, with clear separation between presentation, state management, analytical processing, report synthesis, and persistence. Data flows unidirectionally from the presentation layer down through the analytical core to the report synthesis layer, with the state control layer providing optimization through caching.

The user interacts exclusively with the Presentation Layer through the Streamlit dashboard. When a file is uploaded and parameters are configured, the State Control Layer calculates an MD5 hash of the file and combines it with user selections to create a unique configuration fingerprint. This fingerprint is compared against the previous run's fingerprint stored in session state.

If the fingerprints match (cache hit), the system bypasses the entire Analytical Core Layer and loads pre-computed results directly from the Session State Memory Buffer. This optimization reduces response time from 117+ seconds to under 1.5 seconds for subsequent interactions.

On a cache miss, the data flows through the Analytical Core Layer. The Data Preprocessing module cleans and validates the data, which is then shared in parallel with the EDA, ML Ensemble, and TimeSeries Forecasting modules. These modules operate independently, demonstrating the system's ability to leverage multi-core CPU architectures.

Results from all analytical modules are aggregated by the Transformer Payload Builder in the Report Synthesis Layer. The payload is compressed and validated before being passed to the LLM Narrative Generator. The generated narrative undergoes rigorous numerical grounding validation to ensure 100% data fidelity.

Finally, the validated narrative and analytical payload are compiled into both PDF and Word formats by their respective exporters. The compiled documents are written to the Local File System and made available for download through the Presentation Layer.

**Justification for using the diagram in IntelliSales:**
The System Architecture Diagram provides a high-level structural blueprint of the platform, essential for understanding the overall system organization. It clearly demonstrates the layered architecture pattern, showing how the presentation, analytical core, and document generation layers are separated while maintaining clean interfaces. This diagram is crucial for explaining the cache-gating optimization strategy and the data flow from raw CSV to final executive reports.

---

### 3.2.4 Level-0 Data Flow Diagram (Context Diagram)

**Diagram Title:** Figure 3.3: Level-0 Context-Level Data Flow Diagram

**Purpose of Diagram:** To define the boundaries of the system by mapping data flows between the Business Analyst (external entity) and the IntelliSales engine (system boundary).

**Components/Elements:**

**External Entity:**
- **Business Analyst**: Primary user and stakeholder who interacts with the system

**System Boundary:**
- **IntelliSales Engine**: The complete system represented as a single process bubble

**Data Flows (Inputs):**
1. **Transactional Sales Dataset**: CSV or Excel file containing historical sales data
2. **Target Column Configuration**: User selection of the target variable for analysis
3. **Currency/Metadata Configuration**: User selection of currency symbols and unit types
4. **Analysis Trigger**: User command to initiate the analytical pipeline

**Data Flows (Outputs):**
1. **Interactive Dashboard UI**: Real-time web interface displaying KPIs, charts, and tables
2. **PDF Board Brief**: Compiled PDF document with executive summary and findings
3. **Word DOCX Report**: Editable Word document with formatted analysis and recommendations

**Detailed Explanation:**
The Level-0 DFD establishes the system boundary by showing the IntelliSales Engine as a single process interacting with the Business Analyst. This context-level diagram focuses on the high-level inputs and outputs without revealing internal processing details.

The Business Analyst provides three types of inputs: raw transactional data (CSV/Excel files), configuration parameters (target column selection, currency settings), and control signals (analysis trigger). These inputs flow into the IntelliSales Engine, which processes them internally.

The system produces three types of outputs: an interactive web dashboard for real-time exploration, a PDF document for formal board presentations, and a Word document for editable reports. These outputs flow back to the Business Analyst, completing the data flow cycle.

**Justification for using the diagram in IntelliSales:**
The Level-0 DFD is essential for defining the scope of the system. It clearly establishes what is inside the system (the IntelliSales Engine) and what is outside (the Business Analyst). This diagram sets the context for all subsequent detailed diagrams and ensures that all system requirements are captured within the defined boundary.

---

### 3.2.5 Level-1 Data Flow Diagram (Process Decomposition)

**Diagram Title:** Figure 3.4: Level-1 Process Decomposition Data Flow Diagram

**Purpose of Diagram:** To decompose the central IntelliSales Engine into separate processing steps, showing how data moves through preprocessing, machine learning, forecasting, and exporting.

**Components/Elements:**

**External Entity:**
- **User**: Business Analyst interacting with the system

**Process Blocks:**
- **P1: Data Processing & Cleaning**: Ingests raw files, validates schema, handles missing values, removes outliers
- **P2: Automated EDA Profile**: Computes statistics, correlations, distributions, and generates insights
- **P3: Ensemble ML Trainer**: Trains multiple regression models, evaluates performance, selects best model
- **P4: TimeSeries Forecaster**: Aggregates temporal data, fits SARIMA models, generates forecasts
- **P5: Payload Builder**: Aggregates all analytical results into unified JSON payload
- **P6: Grounded NLG Generator**: Generates narrative text, validates numerical grounding
- **P7: Document Exporter**: Compiles PDF and Word documents from narrative and payload

**Data Stores:**
- **D1: Session State Cache**: Stores intermediate results for cache optimization
- **D2: Local File System**: Stores uploaded files and generated reports

**Data Pathways:**
1. **Input Flow**: User → P1 (Raw CSV File)
2. **Processing Flows**:
   - P1 → P2 (Cleaned DataFrame with metadata)
   - P1 → P3 (Cleaned DataFrame with target column)
   - P1 → P4 (Chronological timeline data)
3. **Aggregation Flows**:
   - P2 → P5 (EDA correlation statistics and insights)
   - P3 → P5 (ML metrics, feature importances, best model info)
   - P4 → P5 (Forecast arrays, confidence intervals, volatility metrics)
4. **Narrative Flow**: P5 → P6 (JSON analytical payload)
5. **Export Flow**: P6 → P7 (Validated text and payload)
6. **Output Flow**: P7 → User (PDF and DOCX report downloads)
7. **Cache Flows**:
   - P5 ↔ D1 (Store/retrieve cached results)
   - P1 ↔ D2 (Read/write uploaded files)
   - P7 → D2 (Write generated reports)

**Detailed Explanation:**
The Level-1 DFD decomposes the single process from Level-0 into seven distinct processes, showing the internal data flow of the IntelliSales Engine. Each process represents a major functional component of the system.

Process P1 (Data Processing & Cleaning) is the entry point. It ingests the raw CSV file from the user, validates the schema, handles missing values using median/mode imputation, removes outliers using the IQR method, and filters duplicate records. The cleaned DataFrame is then passed to three parallel processes: P2 for statistical analysis, P3 for machine learning training, and P4 for time series forecasting.

Process P2 (Automated EDA Profile) computes basic statistics (mean, median, standard deviation), generates correlation matrices, analyzes distributions, and extracts key insights from the data. These statistical results are passed to Process P5.

Process P3 (Ensemble ML Trainer) trains multiple regression models (Ridge, Linear Regression, Random Forest, XGBoost, CatBoost) using chronological walk-forward cross-validation. It evaluates each model using R², RMSE, and MAE metrics, selects the best model, and calculates feature importances. These ML metrics are passed to Process P5.

Process P4 (TimeSeries Forecaster) aggregates the transactional data into periodic totals (e.g., monthly), fits a SARIMA model, generates 6-period forecasts with 95% confidence intervals, and calculates forecast quality metrics (growth percentage, confidence score). These forecast results are passed to Process P5.

Process P5 (Payload Builder) aggregates all analytical results from P2, P3, and P4 into a unified JSON payload structure. It extracts executive KPIs, formats findings, compresses the payload for LLM context limits, and validates the structure. This payload is stored in the Session State Cache (D1) for optimization.

Process P6 (Grounded NLG Generator) takes the compressed payload and generates an executive narrative using LLM APIs. It validates all numbers in the generated text against the source payload using regular expression matching, ensuring 100% data grounding. The validated narrative and payload are passed to Process P7.

Process P7 (Document Exporter) compiles the final reports. It uses ReportLab to generate PDF documents and python-docx to generate Word documents, embedding the narrative, KPI tables, and charts. The compiled documents are written to the Local File System (D2) and made available for download by the user.

The Session State Cache (D1) provides optimization by storing intermediate results. If the user re-runs the analysis with the same configuration, Process P5 can load results directly from the cache instead of recomputing them.

**Justification for using the diagram in IntelliSales:**
The Level-1 DFD is crucial for showing the internal data transformations within the system. It demonstrates how the three core objectives (analytics, forecasting, and exporting) are processed in sequence and how data flows between the different functional modules. This diagram provides the necessary detail for understanding the system's internal processing logic while maintaining clarity by focusing on data flow rather than control flow.

---

### 3.2.6 System Use Case Diagram

**Diagram Title:** Figure 3.5: System Use Case Diagram

**Purpose of Diagram:** To define the functional boundaries of the system by illustrating the actions that a Business Analyst can perform, mapping user roles to system features.

**Components/Elements:**

**Actor:**
- **Business Analyst**: Primary user who interacts with the IntelliSales system to analyze sales data and generate reports

**System Boundary:**
- **IntelliSales System Boundary**: Rectangle enclosing all use cases, representing the system scope

**Use Cases:**
1. **UC1: Upload Sales Dataset**: User uploads CSV or Excel file containing transactional sales data
2. **UC2: Configure Target & Currency Options**: User selects target column for analysis and configures currency symbols
3. **UC3: Trigger Pipeline Analysis**: User initiates the complete analytical pipeline (EDA, ML, Forecasting)
4. **UC4: Review Interactive Leaderboards**: User views model performance comparison tables and rankings
5. **UC5: Generate AI Executive Narrative**: User triggers LLM-based narrative generation with grounding validation
6. **UC6: Download PDF Report**: User downloads compiled PDF board brief
7. **UC7: Download Word DOCX Brief**: User downloads editable Word document

**Relationships:**
- **Association**: Business Analyst → All Use Cases (actor initiates all use cases)
- **Include Relationships** (implicit):
  - UC3 includes UC1 and UC2 (analysis requires uploaded data and configuration)
  - UC5 includes UC3 (narrative generation requires completed analysis)
  - UC6 and UC7 include UC5 (document export requires generated narrative)

**Detailed Explanation:**
The Use Case Diagram models the system from the user's perspective, focusing on what the system does rather than how it does it. The Business Analyst is the primary actor who interacts with all system functions.

The workflow typically follows this sequence:
1. The analyst uploads a sales dataset (UC1) in CSV or Excel format
2. The analyst configures the target column and currency options (UC2) to customize the analysis
3. The analyst triggers the complete pipeline analysis (UC3), which runs EDA, ML training, and forecasting
4. After analysis completes, the analyst reviews the interactive leaderboards (UC4) to understand model performance
5. The analyst generates an AI executive narrative (UC5) which creates a natural language summary with numerical grounding validation
6. Finally, the analyst downloads either a PDF report (UC6) or Word document (UC7) for presentation or further editing

All use cases are initiated by the Business Analyst, demonstrating that the system is designed for self-service business intelligence without requiring technical intervention.

**Justification for using the diagram in IntelliSales:**
The Use Case Diagram is essential for defining the functional requirements of the system from a user-centered perspective. It maps all dashboard features directly to the analyst's tasks, ensuring that all functional requirements identified in Chapter 2 are met. This diagram is particularly useful for stakeholder communication and for verifying that the system addresses all user needs.

---

### 3.2.7 Activity Diagram (System Lifecycle & Decision Logic)

**Diagram Title:** Figure 3.6: System Activity Diagram and Decision Flow

**Purpose of Diagram:** To model the control flow and decision logic of the system lifecycle, including the cache fingerprint validation and dataset-size model gating.

**Components/Elements:**

**Action States:**
- **IngestData**: User uploads CSV/XLS file through Streamlit widget
- **CalculateHash**: System reads file bytes and computes MD5 hash
- **CheckCache**: System compares current fingerprint with cached fingerprint
- **LoadFromCache**: System loads pre-computed results from session state
- **RunPipeline**: System executes complete analytical pipeline
- **AutomatedEDA**: System performs exploratory data analysis
- **ModelGating**: System checks dataset size to determine model policy
- **FitFastEnsemble**: System trains optimized ensemble (skips Gradient Boosting)
- **FitFullEnsemble**: System trains complete ensemble (includes Gradient Boosting)
- **RunForecast**: System executes time series forecasting
- **AssemblePayload**: System aggregates results into unified payload
- **SaveToCache**: System stores results in session state
- **RenderDashboard**: System displays results in Streamlit UI

**Decision Nodes:**
- **CheckCache_Decision**: Cache Match? (Yes/No)
- **ModelGating_Decision**: Dataset Size >= 50,000 rows? (Yes/No)

**Control Flows:**
1. Start → IngestData → CalculateHash → CheckCache
2. CheckCache → CheckCache_Decision
3. CheckCache_Decision → LoadFromCache (if Cache Hit)
4. CheckCache_Decision → RunPipeline (if Cache Miss)
5. RunPipeline → AutomatedEDA → ModelGating → ModelGating_Decision
6. ModelGating_Decision → FitFastEnsemble (if rows >= 50,000)
7. ModelGating_Decision → FitFullEnsemble (if rows < 50,000)
8. FitFastEnsemble → RunForecast
9. FitFullEnsemble → RunForecast
10. RunForecast → AssemblePayload → SaveToCache → RenderDashboard
11. LoadFromCache → RenderDashboard
12. RenderDashboard → End

**Detailed Explanation:**
The Activity Diagram models the dynamic behavior of the system, showing the sequence of activities and decision points. The diagram begins when the user uploads a data file (IngestData). The system immediately calculates an MD5 hash of the file bytes (CalculateHash) to create a unique fingerprint.

The system then checks the session state cache (CheckCache) to see if this fingerprint matches a previously cached analysis. This is the first decision point (CheckCache_Decision). If the fingerprint matches (Cache Hit), the system bypasses all processing and loads pre-computed results directly from the cache (LoadFromCache), then renders the dashboard (RenderDashboard). This optimization reduces response time from 117+ seconds to under 1.5 seconds.

If the fingerprint does not match (Cache Miss), the system executes the complete analytical pipeline (RunPipeline). The pipeline begins with AutomatedEDA, which performs statistical analysis and correlation studies. The results are passed to ModelGating, which checks the dataset size to determine the optimal model training strategy.

This is the second decision point (ModelGating_Decision). If the dataset has 50,000 rows or more, the system executes FitFastEnsemble, which skips the sequential scikit-learn Gradient Boosting model and only trains the multi-threaded CatBoost and XGBoost models. This adaptive gating policy reduces training time by 81.2% while maintaining accuracy within 0.14%.

If the dataset has fewer than 50,000 rows, the system executes FitFullEnsemble, which trains all models including Gradient Boosting to maximize accuracy on smaller datasets where the computational overhead is acceptable.

After model training completes, the system executes RunForecast, which performs time series forecasting using SARIMA models. The forecast results are aggregated with EDA and ML results by AssemblePayload, which creates a unified JSON payload. This payload is saved to the session state cache (SaveToCache) for future optimization.

Finally, the system renders the dashboard (RenderDashboard), displaying all results to the user. Whether the results came from cache or were freshly computed, the user sees the same interface, ensuring a consistent user experience.

**Justification for using the diagram in IntelliSales:**
The Activity Diagram is essential for explaining the decision-making logic of the system, particularly the cache validation mechanism and the adaptive model gating policy. This diagram shows the control flow and decision points that are not visible in data flow diagrams, providing a complete picture of the system's dynamic behavior. It is particularly useful for understanding the optimization strategies that make the system performant at scale.

---

### 3.2.8 Deployment Diagram

**Diagram Title:** Figure 3.7: Deployment Diagram for Client-Side Runtime Environment

**Purpose of Diagram:** To specify the hardware nodes and runtime components of the system, demonstrating local execution and data privacy.

**Components/Elements:**

**Hardware Node:**
- **Client Workstation**: The user's local computer (laptop or desktop)
  - Specifications: Dual-core CPU, 8GB+ RAM, 500GB SSD
  - Operating System: Windows 10/11, macOS 10.15+, or Ubuntu 20.04+

**Execution Components (within Client Workstation):**
- **Web Browser**: Chrome, Firefox, or Edge (renders Streamlit UI)
- **Streamlit Runtime Engine Container**: Python process hosting the application
  - **Streamlit UI Dashboard**: Frontend component handling user interactions
  - **Core Analytics Pipeline**: Backend component executing data processing, ML, and forecasting
  - **Session State Memory Cache**: In-memory cache storing intermediate results
  - **Local Temporary Disk Space**: File system storage for uploaded files and generated reports

**Communication Protocols:**
- **HTTP/WebSockets**: Between Web Browser and Streamlit UI Dashboard
- **In-Memory Data Transfer**: Between Streamlit UI Dashboard and Core Analytics Pipeline
- **File I/O Operations**: Between Core Analytics Pipeline and Local Temporary Disk Space

**Detailed Explanation:**
The Deployment Diagram shows that IntelliSales is designed for completely client-side execution, ensuring maximum data privacy and eliminating cloud dependencies. All components run on the user's local machine within the Client Workstation hardware node.

The Web Browser communicates with the Streamlit Runtime Engine over HTTP/WebSockets. This connection is entirely local (localhost:8501 by default), meaning no data leaves the user's machine. The browser renders the Streamlit UI Dashboard, which handles all user interactions including file uploads, parameter configurations, and download requests.

The Streamlit Runtime Engine hosts the application logic. The UI Dashboard passes user inputs to the Core Analytics Pipeline, which executes all data processing, machine learning training, and time series forecasting. The pipeline uses the Session State Memory Cache to store intermediate results, enabling the cache-gating optimization that reduces response times.

When reports are generated, the Core Analytics Pipeline writes PDF and Word files directly to the Local Temporary Disk Space. These files are then served back to the user through the Streamlit UI Dashboard for download. All file operations occur locally on the user's machine.

This deployment architecture ensures that:
1. **Data Privacy**: No transactional data or customer information is transmitted over external networks
2. **Zero Cloud Costs**: No cloud hosting or API subscription fees
3. **Offline Capability**: The system can run without internet connection (except for optional LLM API calls)
4. **Fast Performance**: Local execution eliminates network latency for data transfer

**Justification for using the diagram in IntelliSales:**
The Deployment Diagram is crucial for demonstrating the system's client-side architecture, which is a key differentiator from cloud-based BI tools. This diagram shows that all calculations run locally on the client's machine, confirming data privacy and eliminating external dependencies. It also helps stakeholders understand the hardware requirements and deployment process.

---

### 3.2.9 Sequence Diagram

**Diagram Title:** Figure 3.8: Sequence Diagram for Complete Analysis Workflow

**Purpose of Diagram:** To show the chronological order of message passing between objects during a complete analysis workflow, providing temporal perspective on object interactions.

**Components/Elements:**

**Objects/Lifelines:**
- **User**: Business Analyst initiating the workflow
- **StreamlitUI**: Presentation layer handling user interactions
- **DataTypeDetector**: Schema analysis component
- **DataPreprocessor**: Data cleaning component
- **AutomatedEDA**: Statistical analysis component
- **EnsembleModelTrainer**: ML training component
- **TimeSeriesForecaster**: Forecasting component
- **TransformerPayloadBuilder**: Payload aggregation component
- **TransformerReportGenerator**: Narrative generation component
- **PDFReportGenerator**: PDF compilation component
- **DocxReportGenerator**: Word compilation component

**Messages (in chronological order):**

1. User → StreamlitUI: uploadFile(csvFile)
2. StreamlitUI → DataTypeDetector: detectSchema(df)
3. DataTypeDetector → StreamlitUI: return schemaInfo
4. StreamlitUI → DataPreprocessor: preprocess(df, schemaInfo, targetCol)
5. DataPreprocessor → StreamlitUI: return cleanedData, metadata
6. StreamlitUI → AutomatedEDA: performEDA(cleanedData, targetCol)
7. AutomatedEDA → StreamlitUI: return edaResults
8. StreamlitUI → EnsembleModelTrainer: trainModels(cleanedData, targetCol)
9. EnsembleModelTrainer → StreamlitUI: return modelResults, featureImportance
10. StreamlitUI → TimeSeriesForecaster: generateForecast(cleanedData, dateCol, targetCol)
11. TimeSeriesForecaster → StreamlitUI: return forecastResults
12. StreamlitUI → TransformerPayloadBuilder: buildPayload(cleanedData, edaResults, modelResults, forecastResults)
13. TransformerPayloadBuilder → StreamlitUI: return compressedPayload
14. StreamlitUI → TransformerReportGenerator: generateNarrative(compressedPayload, provider)
15. TransformerReportGenerator → TransformerReportGenerator: validateGrounding(narrative, payload)
16. TransformerReportGenerator → StreamlitUI: return narrative, auditLog
17. StreamlitUI → PDFReportGenerator: generateReport(compressedPayload, narrative, pdfPath)
18. PDFReportGenerator → StreamlitUI: return pdfPath
19. StreamlitUI → DocxReportGenerator: generateReport(compressedPayload, narrative, docxPath)
20. DocxReportGenerator → StreamlitUI: return docxPath
21. StreamlitUI → User: displayResults(narrative, pdfPath, docxPath)

**Activation Boxes:**
- Each object has an activation box showing when it is actively processing
- Parallel processing: AutomatedEDA, EnsembleModelTrainer, and TimeSeriesForecaster can activate in parallel after DataPreprocessor completes

**Fragments:**
- **Loop Fragment**: For model training (EnsembleModelTrainer iterates through multiple models)
- **Alt Fragment**: For cache validation (if cache hit, skip to payload loading)
- **Opt Fragment**: For optional narrative generation (only if user enables NLG)

**Detailed Explanation:**
The Sequence Diagram shows the temporal order of interactions between objects during a complete analysis workflow. The workflow begins when the User uploads a file through the StreamlitUI (message 1). The UI immediately invokes the DataTypeDetector to analyze the schema (message 2), which returns schema information (message 3).

The UI then passes the data to DataPreprocessor for cleaning (message 4). The preprocessor handles missing values, removes outliers, and returns cleaned data with metadata (message 5). At this point, the workflow branches into three parallel paths.

The UI invokes AutomatedEDA to perform statistical analysis (message 6), which returns EDA results (message 7). Simultaneously, it invokes EnsembleModelTrainer to train ML models (message 8), which returns model results and feature importance (message 9). Also in parallel, it invokes TimeSeriesForecaster to generate forecasts (message 10), which returns forecast results (message 11).

These three components can execute in parallel because they operate on the same cleaned dataset without dependencies on each other's outputs. This parallelism demonstrates the system's ability to leverage multi-core CPU architectures.

Once all analytical components complete, the UI invokes TransformerPayloadBuilder to aggregate all results (message 12). The builder compresses the payload and returns it (message 13). The UI then invokes TransformerReportGenerator to create a narrative (message 14). The generator validates numerical grounding internally (message 15) and returns the narrative with an audit log (message 16).

Finally, the UI invokes both PDFReportGenerator (message 17) and DocxReportGenerator (message 19) in parallel to compile the documents. Each generator returns the file path (messages 18 and 20). The UI displays the results to the user (message 21), completing the workflow.

**Justification for using the diagram in IntelliSales:**
The Sequence Diagram provides a temporal perspective on object interactions that complements the structural perspective provided by the UML Class Diagram. It shows the exact order in which methods are called and how objects communicate over time. This diagram is particularly useful for understanding the parallel processing capabilities of the system and for identifying potential performance bottlenecks in the message passing sequence.

---

### 3.2.10 Communication Diagram

**Diagram Title:** Figure 3.9: Communication Diagram for System Object Interactions

**Purpose of Diagram:** To show the relationships between objects and the messages they exchange, emphasizing the structural organization of the system rather than temporal sequence.

**Components/Elements:**

**Objects (numbered for reference):**
1. **User**: Business Analyst
2. **StreamlitUI**: Presentation layer
3. **DataTypeDetector**: Schema analysis
4. **DataPreprocessor**: Data cleaning
5. **AutomatedEDA**: Statistical analysis
6. **EnsembleModelTrainer**: ML training
7. **TimeSeriesForecaster**: Forecasting
8. **TransformerPayloadBuilder**: Payload aggregation
9. **TransformerReportGenerator**: Narrative generation
10. **PDFReportGenerator**: PDF compilation
11. **DocxReportGenerator**: Word compilation

**Associations (lines connecting objects) with message numbers:**

**User ↔ StreamlitUI:**
- 1: uploadFile(csvFile)
- 21: displayResults(narrative, pdfPath, docxPath)

**StreamlitUI ↔ DataTypeDetector:**
- 2: detectSchema(df)
- 3: return schemaInfo

**StreamlitUI ↔ DataPreprocessor:**
- 4: preprocess(df, schemaInfo, targetCol)
- 5: return cleanedData, metadata

**StreamlitUI ↔ AutomatedEDA:**
- 6: performEDA(cleanedData, targetCol)
- 7: return edaResults

**StreamlitUI ↔ EnsembleModelTrainer:**
- 8: trainModels(cleanedData, targetCol)
- 9: return modelResults, featureImportance

**StreamlitUI ↔ TimeSeriesForecaster:**
- 10: generateForecast(cleanedData, dateCol, targetCol)
- 11: return forecastResults

**StreamlitUI ↔ TransformerPayloadBuilder:**
- 12: buildPayload(cleanedData, edaResults, modelResults, forecastResults)
- 13: return compressedPayload

**StreamlitUI ↔ TransformerReportGenerator:**
- 14: generateNarrative(compressedPayload, provider)
- 16: return narrative, auditLog

**TransformerReportGenerator (self-message):**
- 15: validateGrounding(narrative, payload)

**StreamlitUI ↔ PDFReportGenerator:**
- 17: generateReport(compressedPayload, narrative, pdfPath)
- 18: return pdfPath

**StreamlitUI ↔ DocxReportGenerator:**
- 19: generateReport(compressedPayload, narrative, docxPath)
- 20: return docxPath

**Detailed Explanation:**
The Communication Diagram shows the same interactions as the Sequence Diagram but emphasizes the structural relationships between objects rather than the temporal sequence. Objects are arranged to show their logical grouping and dependencies.

The diagram clearly shows that StreamlitUI is the central coordinator, communicating with all other objects. The User only interacts with StreamlitUI, maintaining a clean separation between the presentation layer and the analytical backend.

The analytical components (AutomatedEDA, EnsembleModelTrainer, TimeSeriesForecaster) are shown as peers that all receive input from StreamlitUI and return results independently. This structural arrangement highlights the parallel processing capability of the system.

The payload and reporting components (TransformerPayloadBuilder, TransformerReportGenerator, PDFReportGenerator, DocxReportGenerator) form a pipeline chain, with results flowing from the payload builder through the narrative generator to the document exporters.

The self-message on TransformerReportGenerator (message 15) shows internal processing (grounding validation) that doesn't involve communication with other objects.

**Justification for using the diagram in IntelliSales:**
The Communication Diagram complements the Sequence Diagram by emphasizing the structural organization of object interactions rather than their temporal sequence. This diagram is particularly useful for understanding which objects communicate with each other and the overall topology of the system. It helps verify that the system has a clean, modular architecture with minimal coupling between components.

---

### 3.2.11 Flow Chart: Data Preprocessing Pipeline

**Diagram Title:** Figure 3.10: Flow Chart for Data Preprocessing Pipeline

**Purpose of Diagram:** To provide a detailed algorithmic flow chart showing the step-by-step process of data preprocessing, including decision points for different data quality scenarios.

**Components/Elements:**

**Start/End Nodes:**
- **START**: Beginning of preprocessing pipeline
- **END**: Completion of preprocessing with cleaned data

**Process Nodes:**
- **Read CSV/Excel File**: Load raw data from uploaded file
- **Detect Schema**: Identify column types and dataset structure
- **Check Missing Values**: Analyze null value distribution
- **Handle Missing Values**: Apply imputation strategy
- **Check Duplicates**: Identify duplicate records
- **Remove Duplicates**: Filter out duplicate rows
- **Detect Outliers**: Calculate IQR boundaries
- **Remove Outliers**: Filter values outside IQR range
- **Validate Date Columns**: Parse and validate datetime columns
- **Calculate Derived Metrics**: Compute additional features if needed
- **Return Cleaned Data**: Output processed DataFrame

**Decision Nodes:**
- **Missing Values > 5%?**: Decision on imputation strategy
- **Missing Values > 20%?**: Decision on row dropping
- **Duplicates Found?**: Decision on duplicate removal
- **Outliers Detected?**: Decision on outlier handling
- **Date Column Valid?**: Decision on date parsing
- **Type 3 Dataset?**: Decision on sales calculation

**Flow Paths:**

1. START → Read CSV/Excel File
2. Read CSV/Excel File → Detect Schema
3. Detect Schema → Check Missing Values
4. Check Missing Values → Missing Values > 5%?
5. Missing Values > 5%? → YES → Missing Values > 20%?
6. Missing Values > 5%? → NO → Check Duplicates
7. Missing Values > 20%? → YES → Drop Rows with Missing Values → Check Duplicates
8. Missing Values > 20%? → NO → Handle Missing Values (Median/Mode Imputation) → Check Duplicates
9. Check Duplicates → Duplicates Found?
10. Duplicates Found? → YES → Remove Duplicates → Detect Outliers
11. Duplicates Found? → NO → Detect Outliers
12. Detect Outliers → Outliers Detected?
13. Outliers Detected? → YES → Remove Outliers → Validate Date Columns
14. Outliers Detected? → NO → Validate Date Columns
15. Validate Date Columns → Date Column Valid?
16. Date Column Valid? → YES → Type 3 Dataset?
17. Date Column Valid? → NO → Construct Date from Year/Month → Type 3 Dataset?
18. Type 3 Dataset? → YES → Calculate Sales (Price × Quantity) → Return Cleaned Data
19. Type 3 Dataset? → NO → Return Cleaned Data
20. Return Cleaned Data → END

**Detailed Explanation:**
The Flow Chart provides a detailed algorithmic view of the data preprocessing pipeline, showing the exact sequence of operations and decision points. The pipeline begins by reading the uploaded file (Read CSV/Excel File) and detecting its schema (Detect Schema).

The system first checks for missing values (Check Missing Values). If missing values exceed 5% of the data, the system checks if they exceed 20%. If more than 20% are missing, the system drops rows with missing values to maintain data quality. If between 5% and 20% are missing, the system applies median imputation for numeric columns and mode imputation for categorical columns (Handle Missing Values).

The system then checks for duplicate records (Check Duplicates). If duplicates are found, they are removed (Remove Duplicates) to prevent bias in analysis.

Next, the system detects outliers using the Interquartile Range (IQR) method (Detect Outliers). Values below Q1 - 1.5×IQR or above Q3 + 1.5×IQR are considered outliers. If outliers are detected, they are removed (Remove Outliers) to prevent model skewing.

The system validates date columns (Validate Date Columns). If a valid date column exists, it proceeds normally. If not, it attempts to construct a date from separate year and month columns (Construct Date from Year/Month).

Finally, the system checks if this is a Type 3 dataset (has price and quantity but no sales column). If so, it calculates sales as price × quantity (Calculate Sales). The cleaned data is then returned (Return Cleaned Data).

**Justification for using the diagram in IntelliSales:**
The Flow Chart provides algorithmic detail that complements the higher-level design diagrams. It shows the exact logic of the data preprocessing pipeline, including all decision points and error handling scenarios. This diagram is particularly useful for implementation and for understanding how the system handles various data quality issues.

---

### 3.2.12 Block Diagram: ML Ensemble Training Process

**Diagram Title:** Figure 3.11: Block Diagram for ML Ensemble Training Process

**Purpose of Diagram:** To show the high-level block structure of the machine learning ensemble training process, illustrating the parallel model training and evaluation workflow.

**Components/Elements:**

**Input Block:**
- **Cleaned DataFrame**: Preprocessed data with target column
- **Target Column**: Selected variable for prediction
- **Leakage Rules**: Rules for excluding features that cause data leakage

**Processing Blocks (Parallel):**

**Block A: Linear Models**
- **Linear Regression Trainer**: Fits basic linear regression
- **Ridge Regression Trainer**: Fits ridge regression with L2 regularization
- **Output**: Model objects, R², RMSE, MAE scores

**Block B: Tree-Based Models**
- **Random Forest Trainer**: Fits random forest with 150 trees
- **XGBoost Trainer**: Fits XGBoost with 200 estimators
- **CatBoost Trainer**: Fits CatBoost with 200 iterations
- **Output**: Model objects, R², RMSE, MAE scores, feature importance

**Block C: Adaptive Gating Logic**
- **Dataset Size Checker**: Evaluates row count
- **Gradient Boosting Skipper**: Conditionally skips GB on large datasets
- **Downsampler**: Applies sampling for very large datasets
- **Output**: Model selection policy

**Evaluation Block:**
- **Cross-Validation Engine**: Performs walk-forward CV
- **Metrics Calculator**: Computes R², RMSE, MAE for each model
- **Overfitting Detector**: Calculates train-test gap
- **Output**: Performance comparison table

**Selection Block:**
- **Model Ranker**: Ranks models by combined score
- **Best Model Selector**: Selects top-performing model
- **Feature Importance Extractor**: Extracts SHAP/feature importance
- **Output**: Best model, feature importance dictionary

**Output Block:**
- **Model Results Dictionary**: All model metrics and rankings
- **Best Model Object**: Serialized best model for future use
- **Feature Importance**: Dictionary of feature importance scores

**Detailed Explanation:**
The Block Diagram shows the ML ensemble training process as a series of interconnected blocks. The process begins with the input block providing the cleaned DataFrame, target column, and leakage rules.

The processing is divided into three parallel blocks. Block A trains linear models (Linear Regression and Ridge) which serve as baselines. Block B trains tree-based models (Random Forest, XGBoost, CatBoost) which typically provide better performance for sales prediction. Block C implements adaptive gating logic that checks dataset size and conditionally skips Gradient Boosting on large datasets to optimize performance.

All trained models pass to the Evaluation Block, which performs walk-forward cross-validation to ensure temporal validity. The Metrics Calculator computes R², RMSE, and MAE for each model. The Overfitting Detector calculates the gap between training and test scores to identify models that may be overfitting.

The Selection Block ranks all models by a combined score (weighted average of R², RMSE, MAE, CV score, and overfitting penalty). The Best Model Selector identifies the top-performing model. The Feature Importance Extractor computes feature importance scores using the best model's built-in methods or SHAP values.

The output block provides three outputs: a dictionary with all model metrics for the leaderboard, the best model object serialized for future use, and a feature importance dictionary for interpretation.

**Justification for using the diagram in IntelliSales:**
The Block Diagram provides a high-level view of the ML ensemble training process that complements the detailed algorithmic flow charts. It shows the parallel processing structure and the modular organization of the training pipeline. This diagram is particularly useful for understanding the overall architecture of the ML system and how different components interact.

---

## Summary of Section 3.2

Section 3.2 provides a comprehensive detailed design of the IntelliSales platform using multiple structured analysis and design tools:

1. **UML Class Diagram**: Shows the Object-Oriented structure with classes, attributes, methods, and relationships
2. **System Architecture Diagram**: Illustrates the layered architecture from presentation to persistence
3. **Level-0 DFD**: Defines system boundaries and external entities
4. **Level-1 DFD**: Decomposes processes and shows internal data flow
5. **Use Case Diagram**: Maps user roles to system features
6. **Activity Diagram**: Models control flow and decision logic
7. **Deployment Diagram**: Shows hardware nodes and runtime components
8. **Sequence Diagram**: Shows chronological message passing between objects
9. **Communication Diagram**: Shows structural relationships between objects
10. **Flow Chart**: Provides algorithmic detail for data preprocessing
11. **Block Diagram**: Shows high-level structure of ML ensemble training

These diagrams collectively address all objectives listed in the synopsis presentation:
- Sales analytics and business insights (EDA, ML modules)
- Sales forecasting (TimeSeries Forecaster)
- Automated report generation (NLG and Export modules)

The design follows the Object-Oriented Design approach justified in Section 3.1, with clear separation of concerns, loose coupling, and high cohesion. All diagrams include detailed explanations and justifications for their inclusion in the IntelliSales context.

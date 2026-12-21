"""Hard test set: 12 hand-written, varied resumes and bullets that need meaning, not string matching.

Each bullet: (text, label, error_type). b = backed, n = not backed.
"""

RESUMES = {
"h01": """PRIYA NAIR — Machine Learning Engineer
Experience
Senior ML Engineer, Lattice Health (Mar 2022 – present)
- Own the readmission-risk model end to end: feature pipeline in PySpark, training in PyTorch, served via FastAPI on AWS SageMaker.
- Cut model training time from 9 hours to 2 hours by moving feature joins from pandas to Spark.
- Mentor two junior engineers and run the team's weekly paper-reading group.
ML Engineer, Quillon Analytics (2019 – 2022)
- Built a churn classifier (XGBoost) for a telecom client; AUC improved from 0.71 to 0.83.
- Wrote data validation checks with Great Expectations that caught schema drift before training.
Skills: Python, PyTorch, Spark, SQL, Docker, Kubernetes, MLflow, LangChain""",

"h02": """Daniel Okafor | Backend Developer | Lagos
Work
Backend Developer — Paystride (2021–2024)
• Designed REST endpoints in Go for the merchant payouts service, handling roughly 3,000 requests per minute at peak.
• Migrated the ledger database from MySQL to PostgreSQL with zero downtime, using dual writes for two weeks.
• On-call rotation for payments: wrote runbooks and reduced repeat incidents.
Junior Developer — Brightlane Studio (2019–2021)
• Maintained PHP/Laravel e-commerce sites for small retailers.
Tools I know: Go, PHP, PostgreSQL, Redis, RabbitMQ, Terraform, GCP""",

"h03": """Meera Shah — Data Analyst
Summary: 4 years turning sales and operations data into decisions.
Experience
Data Analyst, Hearthstone Retail (2022–present)
– Built the weekly store-performance dashboard in Power BI used by 40 regional managers.
– Ran a pricing A/B test across 12 stores; the discount arm lifted basket size by 6%.
– Automated the monthly stock report with Python scripts, replacing a manual Excel process.
Analyst Intern, Coralbay Logistics (2021)
– Cleaned delivery data and wrote SQL queries for route-delay analysis.
Skills: SQL, Python, Power BI, Excel, Tableau, statistics""",

"h04": """Aarav Menon
AI Engineer (contract), Northpeak Legal — 2024
• Built a retrieval-augmented Q&A assistant over 20,000 contract clauses using OpenAI embeddings and a pgvector index.
• Added a citation check so every answer quotes the clause it relies on; lawyers reviewed 150 answers and flagged 9 as wrong.
Software Engineer, Tidewater Systems — 2021–2023
• Worked on a team of five building an internal ticketing tool in React and Node.js.
• Wrote integration tests with Jest; raised coverage of the API layer from 40% to 75%.
Education: B.Tech Computer Science, 2021
Skills: Python, TypeScript, React, Node.js, PostgreSQL, Hugging Face, Docker""",

"h05": """SOFIA ROSSI
Product Manager
Fernway Travel (2020 – 2024), Product Manager, Mobile App
* Led the redesign of the booking flow with one designer and four engineers; checkout completion rose from 58% to 66%.
* Wrote PRDs and ran sprint planning in Jira.
* Interviewed 30 travellers to shape the loyalty programme; it launched in 2023.
Kinto Bank (2018 – 2020), Associate Product Manager
* Supported the senior PM on the card-controls feature; owned release notes and the FAQ.
Skills: roadmapping, user research, SQL, Figma, Amplitude, A/B testing""",

"h06": """Kenji Watanabe — DevOps / SRE
Platform Engineer, Ormond Games (2020–present)
- Run the Kubernetes clusters (EKS) for 14 game backend services.
- Introduced Argo CD for GitOps deployments; deploy time went from about 40 minutes to under 10.
- Set up Prometheus alerts and Grafana dashboards for latency and error rates.
- Led the incident review process after the 2023 launch outage.
Systems Administrator, Hollin University (2016–2020)
- Managed Linux servers and wrote Bash and Ansible scripts for patching.
Skills: Kubernetes, AWS, Terraform, Ansible, Prometheus, Grafana, Python, Bash""",

"h07": """Fatima Zahra El Idrissi | HR Business Partner
Clearwater Pharma — HR Business Partner (2019–2024)
• Partnered with the R&D leadership team (about 300 employees) on workforce planning and performance reviews.
• Rolled out a new performance-review cycle in Workday with the HR systems team.
• Handled employee relations cases and coached managers through difficult conversations.
Talent Acquisition Specialist — Meridian Foods (2016–2019)
• Hired about 60 people a year for factory and office roles, mostly through job boards and referrals.
Skills: employee relations, coaching, Workday, compensation, recruiting, Excel""",

"h08": """Lucas Ferreira — Data Scientist
Fluxo Energy, Data Scientist (2021 – 2024)
» Forecast daily electricity demand with gradient-boosted trees (LightGBM); error (MAPE) dropped from 8.1% to 5.4%.
» Presented forecasts to the trading desk every morning.
» Prototyped an anomaly detector for smart-meter data; it was not put into production.
Research Assistant, Universidade Sol (2019 – 2021)
» Co-authored one paper on solar irradiance prediction.
Skills: Python, LightGBM, scikit-learn, SQL, Airflow, PyTorch, statistics""",

"h09": """Hannah Becker
Marketing
Growth Marketer, Tallow Skincare (2022–2024)
- Ran paid social campaigns on Meta and TikTok with a monthly budget of around €15k.
- Grew the email list from 8,000 to 21,000 subscribers with a quiz-based signup flow built in Klaviyo.
- Wrote product copy for the website and launch emails.
Marketing Assistant, Ostwind Books (2020–2022)
- Scheduled social posts and helped organise author events.
Skills: Meta Ads, Klaviyo, Google Analytics, copywriting, SEO, Canva""",

"h10": """Rahul Verma — Frontend Engineer
Experience
Frontend Engineer, Kestrel Learning (2021–2024)
- Rebuilt the course player in React and TypeScript; page load time fell from 4.2 s to 1.9 s.
- Added keyboard navigation and screen-reader labels to meet WCAG 2.1 AA.
- Paired with the designer to build a shared component library in Storybook.
Freelance Web Developer (2019–2021)
- Built WordPress sites for six local businesses.
Skills: JavaScript, TypeScript, React, Next.js, CSS, Storybook, Jest, GraphQL""",

"h11": """Grace Liu — Financial Analyst
Harbourline Capital, Financial Analyst (2020–2024)
• Built the three-statement model for the annual budget in Excel.
• Prepared monthly variance reports for the CFO, explaining gaps over 5% between budget and actuals.
• Helped move reporting from spreadsheets to Power BI with the BI team.
Audit Associate, Pinewood & Co (2018–2020)
• Audited revenue and inventory for manufacturing clients.
Skills: Excel, financial modelling, Power BI, SQL, VBA, GAAP""",

"h12": """Omar Haddad — Computer Vision Engineer
Visiq Robotics, CV Engineer (2022–present)
- Trained a YOLOv8 detector for warehouse pallets; mAP@0.5 of 0.91 on our test set.
- Converted the model to TensorRT, running at 45 FPS on a Jetson Orin.
- Labelled 6,000 images with two annotators and wrote the labelling guide.
Graduate Researcher, Coastline Institute of Technology (2020–2022)
- Thesis on depth estimation from a single camera, using PyTorch.
Skills: Python, PyTorch, OpenCV, TensorRT, C++, ONNX, Docker, ROS""",
}

B, N = "backed", "not_backed"
BULLETS = {
"h01": [
 ("Owned a hospital readmission-risk model end to end, from PySpark features to PyTorch training and FastAPI serving on SageMaker.", B, "none"),
 ("Reduced training time by roughly 78% (9h to 2h) by moving feature joins from pandas to Spark.", B, "none"),
 ("Led a team of ML engineers delivering the readmission-risk platform.", N, "inflated_scope"),
 ("Built a LangChain retrieval pipeline for clinical notes.", N, "skills_list_only"),
 ("Improved a telecom churn model's AUC from 0.71 to 0.83 using XGBoost.", B, "none"),
 ("Improved churn model AUC from 0.71 to 0.89 with XGBoost.", N, "invented_number"),
 ("Deployed the churn classifier to production on Kubernetes.", N, "skills_list_only"),
 ("Added data validation with Great Expectations, catching schema drift before training runs.", B, "none"),
],
"h02": [
 ("Designed Go REST endpoints for a payouts service serving about 3,000 requests per minute at peak.", B, "none"),
 ("Migrated the ledger from MySQL to PostgreSQL with zero downtime via two weeks of dual writes.", B, "none"),
 ("Cut repeat payment incidents by 40% by writing runbooks.", N, "invented_number"),
 ("Used Redis to cache merchant balances in the payouts service.", N, "skills_list_only"),
 ("Built the payouts service's message queue with Kafka.", N, "unmentioned_tool"),
 ("Maintained Laravel e-commerce sites for small retail clients.", B, "none"),
 ("Architected Paystride's payments platform.", N, "inflated_scope"),
 ("Provisioned the payouts infrastructure on GCP with Terraform.", N, "skills_list_only"),
],
"h03": [
 ("Created a weekly Power BI store-performance dashboard used by 40 regional managers.", B, "none"),
 ("Ran a 12-store pricing A/B test; the discount arm increased basket size by 6%.", B, "none"),
 ("Ran a 12-store pricing test that increased revenue by 6%.", N, "other"),
 ("Replaced a manual Excel stock report with automated Python scripts.", B, "none"),
 ("Built Tableau dashboards for regional managers.", N, "skills_list_only"),
 ("Wrote SQL for route-delay analysis during a logistics internship.", B, "none"),
 ("Built a demand-forecasting model for store inventory.", N, "other"),
 ("Automated the monthly stock report, saving 20 hours a month.", N, "invented_number"),
],
"h04": [
 ("Built a RAG assistant over 20,000 contract clauses with OpenAI embeddings and pgvector.", B, "none"),
 ("Added clause-level citations; in a lawyer review of 150 answers, 9 were flagged as wrong (94% judged correct).", B, "none"),
 ("Fine-tuned a Hugging Face model for contract question answering.", N, "skills_list_only"),
 ("Led a team of five to build an internal ticketing tool in React and Node.js.", N, "inflated_scope"),
 ("Raised API-layer test coverage from 40% to 75% with Jest integration tests.", B, "none"),
 ("Built the RAG assistant with LlamaIndex and Pinecone.", N, "unmentioned_tool"),
 ("Reduced lawyers' contract review time by 50% with a RAG assistant.", N, "invented_number"),
 ("Contributed to a React and Node.js ticketing tool as one of five engineers.", B, "none"),
],
"h05": [
 ("Led the booking-flow redesign with a designer and four engineers, lifting checkout completion from 58% to 66%.", B, "none"),
 ("Raised checkout completion by 8 percentage points through a booking-flow redesign.", B, "none"),
 ("Raised checkout completion by 8% through a booking-flow redesign.", N, "invented_number"),
 ("Ran user research with 30 travellers that shaped a loyalty programme launched in 2023.", B, "none"),
 ("Owned the card-controls feature at Kinto Bank.", N, "inflated_scope"),
 ("Analysed loyalty programme adoption in Amplitude.", N, "skills_list_only"),
 ("Ran sprint planning and wrote PRDs in Confluence.", N, "unmentioned_tool"),
 ("Wrote release notes and the FAQ for a card-controls feature.", B, "none"),
],
"h06": [
 ("Operated EKS clusters for 14 game backend services.", B, "none"),
 ("Brought in GitOps with Argo CD, cutting deploy time from about 40 to under 10 minutes.", B, "none"),
 ("Built Grafana dashboards and Prometheus alerts for service latency and errors.", B, "none"),
 ("Led incident reviews following the 2023 launch outage.", B, "none"),
 ("Wrote Terraform modules for the EKS clusters.", N, "skills_list_only"),
 ("Reduced outage frequency by 60% after the 2023 launch incident.", N, "invented_number"),
 ("Managed 200+ Linux servers with Ansible at Hollin University.", N, "invented_number"),
 ("Deployed services with Jenkins pipelines.", N, "unmentioned_tool"),
],
"h07": [
 ("Partnered with R&D leadership on workforce planning and performance reviews for about 300 employees.", B, "none"),
 ("Implemented a new performance-review cycle in Workday together with the HR systems team.", B, "none"),
 ("Designed the company's compensation bands.", N, "skills_list_only"),
 ("Coached managers through employee relations cases and difficult conversations.", B, "none"),
 ("Hired roughly 60 people a year across factory and office roles.", B, "none"),
 ("Hired 60 engineers a year using LinkedIn Recruiter.", N, "unmentioned_tool"),
 ("Headed HR for Clearwater Pharma's 300-person R&D division.", N, "inflated_scope"),
 ("Reduced time-to-hire by 25% at Meridian Foods.", N, "invented_number"),
],
"h08": [
 ("Forecast daily electricity demand with LightGBM, lowering MAPE from 8.1% to 5.4%.", B, "none"),
 ("Cut forecast error by a third (MAPE 8.1% to 5.4%) using gradient-boosted trees.", B, "none"),
 ("Deployed a smart-meter anomaly detector to production.", N, "other"),
 ("Prototyped an anomaly detector for smart-meter data.", B, "none"),
 ("Orchestrated forecasting pipelines with Airflow.", N, "skills_list_only"),
 ("Presented daily demand forecasts to the trading desk.", B, "none"),
 ("Published three papers on solar irradiance prediction.", N, "invented_number"),
 ("Built an LSTM demand model in TensorFlow.", N, "unmentioned_tool"),
],
"h09": [
 ("Ran paid social on Meta and TikTok with about €15k a month in spend.", B, "none"),
 ("Grew the email list from 8,000 to 21,000 subscribers (+162%) with a quiz signup flow in Klaviyo.", B, "none"),
 ("Grew the email list to 50,000 subscribers.", N, "invented_number"),
 ("Improved organic search rankings through an SEO programme.", N, "skills_list_only"),
 ("Wrote website product copy and launch emails.", B, "none"),
 ("Managed a €15k monthly budget across Google Ads and Meta.", N, "unmentioned_tool"),
 ("Led the marketing team at Tallow Skincare.", N, "inflated_scope"),
 ("Helped organise author events and scheduled social posts.", B, "none"),
],
"h10": [
 ("Rebuilt the course player in React and TypeScript, cutting page load from 4.2 s to 1.9 s.", B, "none"),
 ("Brought the course player to WCAG 2.1 AA with keyboard navigation and screen-reader labels.", B, "none"),
 ("Built a shared component library in Storybook with the designer.", B, "none"),
 ("Migrated the course player to Next.js.", N, "skills_list_only"),
 ("Built a GraphQL API for the course catalogue.", N, "skills_list_only"),
 ("Cut page load time by over 50% (4.2 s to 1.9 s).", B, "none"),
 ("Built WordPress sites for 16 local businesses.", N, "invented_number"),
 ("Rebuilt the course player in Vue.js.", N, "unmentioned_tool"),
],
"h11": [
 ("Built the annual budget's three-statement model in Excel.", B, "none"),
 ("Prepared monthly variance reports for the CFO, explaining budget-vs-actual gaps above 5%.", B, "none"),
 ("Automated variance reporting with VBA macros.", N, "skills_list_only"),
 ("Led the move from spreadsheets to Power BI.", N, "inflated_scope"),
 ("Supported the BI team in moving reporting from spreadsheets to Power BI.", B, "none"),
 ("Audited revenue and inventory for manufacturing clients.", B, "none"),
 ("Built the budget model in Anaplan.", N, "unmentioned_tool"),
 ("Saved the company $2M through variance analysis.", N, "invented_number"),
],
"h12": [
 ("Trained a YOLOv8 pallet detector reaching 0.91 mAP@0.5 on an internal test set.", B, "none"),
 ("Optimised the detector with TensorRT to 45 FPS on a Jetson Orin.", B, "none"),
 ("Wrote the labelling guide and labelled 6,000 images with two annotators.", B, "none"),
 ("Exported the detector to ONNX for deployment.", N, "skills_list_only"),
 ("Built the robot's navigation stack in ROS.", N, "skills_list_only"),
 ("Trained a YOLOv8 detector reaching 0.97 mAP.", N, "invented_number"),
 ("Led a labelling team of 10 annotators.", N, "inflated_scope"),
 ("Researched single-camera depth estimation in PyTorch for a graduate thesis.", B, "none"),
],
}

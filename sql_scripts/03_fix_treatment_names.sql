use diagnosebot;

# Repairs databases loaded before 02_all_table_insert.sql was corrected.
# Hypothyroidism's treatment row was stored under 'Hyperthyroidism', leaving two
# conflicting rows for one disease and none for the other.
# Safe to run more than once. New databases do not need it.
# (Filtering on the key column keeps MySQL Workbench's safe-update mode happy.)
update treatment set DiseaseName = 'Hypothyroidism'
where TreatmentID > 0
  and DiseaseName = 'Hyperthyroidism'
  and Immediate = 'Reduce stress'
  and SecondStep = 'Exercise'
  and ThirdStep = 'Eat healthy'
  and LongTerm = 'Get proper sleep';

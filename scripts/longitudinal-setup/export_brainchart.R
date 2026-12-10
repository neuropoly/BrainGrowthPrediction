# Export the BrainChart population median (50th centile) curves for GMV, WMV and ventricles, ages 0-9
# postnatal years, per sex, from the fitted GAMLSS objects shared in the Lifespan repository
# (Bethlehem, Seidlitz, White et al., Nature 2022; https://github.com/brainchart/lifespan, CC BY-NC-ND 4.0:
#  use for the analysis, do not redistribute the exported curves).
#   git clone https://github.com/brainchart/lifespan $HOME/brainchart_lifespan
#   Rscript export_brainchart.R $HOME/brainchart_lifespan $L/brainchart_median.csv
# Age: 211.data-setup.r fits AgeTransformed = log(age_days). The curves include fetal scans from mid-gestation,
# which a log of postnatal age could not represent, so age_days is counted from conception:
# postnatal age + 280 days (40 weeks).
POSTCONCEPTION_OFFSET <- 280
args <- commandArgs(trailingOnly = TRUE)
repo <- normalizePath(args[1]); out <- args[2]
setwd(repo)
for (f in c("100.common-variables.r", "101.common-functions.r", "300.variables.r", "301.functions.r")) source(f)
days <- POSTCONCEPTION_OFFSET + seq(0, 9 * 365.25, by = 7)          # weekly, birth to 9 years
grid <- expand.grid(AgeTransformed = log(days), sex = c("Female", "Male"))
res <- data.frame(age_days_pc = exp(grid$AgeTransformed),
                  age_months_postnatal = (exp(grid$AgeTransformed) - POSTCONCEPTION_OFFSET) / 30.4375,
                  sex = grid$sex)
for (ph in c("GMV", "WMV", "Ventricles", "sGMV")) {
  FIT <- readRDS(file.path("Share", "OriginalModels", paste0("FIT_", ph, ".rds")))
  CURVE <- Apply.Param(NEWData = grid, FITParam = FIT$param)
  res[[ph]] <- CURVE$PRED.m500.pop                                   # population median (units cancel in ratios)
}
write.csv(res, out, row.names = FALSE)
cat("[brainchart] wrote", out, "with", nrow(res), "rows\n")
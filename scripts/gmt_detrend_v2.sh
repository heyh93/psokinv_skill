#!/usr/bin/env bash
#===============================================================================
# Long-wavelength signal suppression (polynomial detrending) with GMT grdtrend
#
# Method:
#   1) Build a 0/1 weight grid: nodes inside the deformation zone (rectangle
#      given by -R, or arbitrary polygons from -M) get weight 0, nodes outside
#      get weight 1;
#   2) grdtrend -W performs a weighted least-squares fit of a low-order
#      polynomial trend surface (nodes with weight 0 are completely excluded
#      from the fit, i.e. "not considered in the analysis");
#   3) grdmath computes original grid - trend surface = residual field; the
#      trend is evaluated over the whole grid (including the deformation
#      zone), so the subtraction is valid everywhere.
#
# Why weights instead of setting the deformation zone to NaN first:
#   grdtrend does skip NaN nodes during fitting, but its -T/-D output grids
#   are also written with NaN at exactly those locations, so the deformation
#   zone would end up empty in the "original - model" result. With 0/1
#   weights, the input grid keeps valid values inside the zone and the trend
#   surface is evaluated everywhere.
#
# Usage example:
#   bash suppress_longwave.sh -i unwrap.grd -R 102.5/103.8/31.2/32.4 -N6 -p
#
# Required:
#   -i  Input grid file (any .grd/.nc readable by GMT)
#   -R  Deformation zone lonmin/lonmax/latmin/latmax (excluded from the fit)
# Optional:
#   -M  Custom polygon file instead of the -R rectangle (may contain several
#       polygons; mutually exclusive with -R)
#   -N  Number of trend parameters: 3=plane, 6=quadratic, 10=cubic (default 6)
#   -f  Turn off robust fitting (robust -Nr is on by default)
#   -o  Output residual grid (default <input_basename>_detrend.grd)
#   -t  Output trend-surface grid (default <input_basename>_trend.grd)
#   -p  Plot a 3-panel figure (original / trend / residual) as PNG
#   -k  Keep intermediate files (weight grid, deformation polygon)
#   -h  Show this help
#
# Requires: GMT >= 6.0
#
# Note: every run appends its command line and parameters to
#       ./suppress_longwave_run.log (in the current directory).
#===============================================================================
set -euo pipefail

#----------------------------- Defaults ----------------------------------------
INPUT=""
DEFORM_R=""
POLY_FILE=""
NPAR=6            # trend parameters: 3=plane, 6=quadratic, 10=cubic
ROBUST=1          # 1=robust fit (-N+r), 0=plain least squares
OUTPUT=""
TREND=""
PLOT=0
KEEP=0

# Run-log settings: every run appends its parameters to this file (in cwd)
CMDLINE=$(printf '%q ' "$0" "$@")
LOG="suppress_longwave_run.log"
LOG_STARTED=0

usage() { sed -n '2,/^set -euo/p' "$0" | sed 's/^#\s\?//;1d;$d'; exit "${1:-0}"; }

#----------------------------- Parse options -----------------------------------
while getopts "i:R:M:N:o:t:fpkh" opt; do
    case $opt in
        i) INPUT=$OPTARG ;;
        R) DEFORM_R=$OPTARG ;;
        M) POLY_FILE=$OPTARG ;;
        N) NPAR=$OPTARG ;;
        o) OUTPUT=$OPTARG ;;
        t) TREND=$OPTARG ;;
        f) ROBUST=0 ;;
        p) PLOT=1 ;;
        k) KEEP=1 ;;
        h) usage 0 ;;
        *) usage 1 ;;
    esac
done

#----------------------------- Checks ------------------------------------------
command -v gmt >/dev/null 2>&1 || { echo "ERROR: gmt not found, please install GMT (>=6.0)"; exit 1; }
[ -n "$INPUT" ] || { echo "ERROR: an input grid must be given with -i"; usage 1; }
[ -f "$INPUT" ] || { echo "ERROR: input file not found: $INPUT"; exit 1; }
if [ -z "$DEFORM_R" ] && [ -z "$POLY_FILE" ]; then
    echo "ERROR: specify the deformation zone with -R lonmin/lonmax/latmin/latmax or -M polygon_file"; usage 1
fi
if [ -n "$POLY_FILE" ] && [ ! -f "$POLY_FILE" ]; then
    echo "ERROR: polygon file not found: $POLY_FILE"; exit 1
fi
[ "$NPAR" -ge 1 ] && [ "$NPAR" -le 10 ] 2>/dev/null || { echo "ERROR: -N must be between 1 and 10"; exit 1; }

BASE=${INPUT%.*}
: "${OUTPUT:=${BASE}_detrend.grd}"
: "${TREND:=${BASE}_trend.grd}"
COEF="${BASE}_trend_coeffs.txt"

WORK=$(mktemp -d)
trap 'rc=$?; rm -rf "$WORK"; if [ "$LOG_STARTED" = 1 ] && [ $rc -ne 0 ]; then echo "Status      : FAILED (exit code $rc)" >> "$LOG"; fi' EXIT
WGRD="$WORK/weights.grd"
POLY="$WORK/deform_poly.txt"

#----------------------------- Run log ----------------------------------------
{
    echo "====================================================================="
    echo "Run time    : $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "Command     : $CMDLINE"
    echo "Work dir    : $(pwd)"
    echo "GMT version : $(gmt --version)"
    echo "Parameters  :"
    echo "  input grid      : $INPUT"
    if [ -n "$POLY_FILE" ]; then
        echo "  deformation zone: polygon file = $POLY_FILE"
    else
        echo "  deformation zone: -R$DEFORM_R"
    fi
    echo "  trend params -N : $NPAR"
    if [ "$ROBUST" -eq 1 ]; then
        echo "  robust fit      : on (-N${NPAR}r)"
    else
        echo "  robust fit      : off"
    fi
    echo "  residual output : $OUTPUT"
    echo "  trend output    : $TREND"
    echo "  coeffs file     : $COEF"
    echo "  plot            : $([ "$PLOT" -eq 1 ] && echo yes || echo no)"
    echo "  keep temps      : $([ "$KEEP" -eq 1 ] && echo yes || echo no)"
} >> "$LOG"
LOG_STARTED=1

#-------------------- 1. Build the deformation-zone polygon --------------------
if [ -n "$POLY_FILE" ]; then
    POLY="$POLY_FILE"
else
    IFS='/' read -r LONMIN LONMAX LATMIN LATMAX <<< "$DEFORM_R"
    for v in "$LONMIN" "$LONMAX" "$LATMIN" "$LATMAX"; do
        [ -n "$v" ] || { echo "ERROR: -R must be lonmin/lonmax/latmin/latmax"; exit 1; }
    done
    cat > "$POLY" <<EOF
$LONMIN $LATMIN
$LONMAX $LATMIN
$LONMAX $LATMAX
$LONMIN $LATMAX
EOF
fi

#-------------------- 2. Build the 0/1 weight grid -----------------------------
# The weight grid shares the exact region, spacing and registration of the
# input grid: inside/boundary of the deformation zone = 0 (excluded from the
# fit), outside = 1.
FULL_R=$(gmt grdinfo -I- "$INPUT")      # e.g. -Rlonmin/lonmax/latmin/latmax
INC=$(gmt grdinfo -I  "$INPUT")         # e.g. -Idlon/dlat
REG=""
if gmt grdinfo "$INPUT" | grep -qi "pixel node registration"; then REG="-r"; fi

gmt grdmask "$POLY" $FULL_R $INC $REG -G"$WGRD" -N1/0/0
# Note: -N order is out/edge/in, i.e. outside=1 / edge=0 / inside=0.
# If nodes exactly on the polygon boundary should still contribute to the
# fit, change -N1/0/0 to -N1/1/0.

# Sanity checks: the deformation zone must not cover the whole grid, and
# should cover at least one node.
WSTAT=$(gmt grdinfo -C "$WGRD" | awk '{print ($6==$7) ? $6 : "ok"}')
if [ "$WSTAT" = "0" ]; then
    echo "ERROR: the deformation zone covers the entire grid; no nodes left to fit."; exit 1
elif [ "$WSTAT" = "1" ]; then
    echo "WARNING: the deformation zone covers no grid node; check that -R/-M intersects the data region."
fi

#-------------------- 3. Weighted trend-surface fit ----------------------------
RSUF=""
[ "$ROBUST" -eq 1 ] && RSUF="r"

echo "==> Fitting trend surface: grdtrend -N${NPAR}${RSUF} (deformation zone has weight 0)"
# grdtrend reports the model coefficients (Legendre basis, normalized
# coordinates) on stderr, not stdout, so the streams are merged before the
# coefficient lines are extracted; the full verbose log is kept in $WORK.
# Note: with the robust option grdtrend overwrites the -W file with the final
# robust weights; a temporary file is used here, so this is harmless.
gmt grdtrend "$INPUT" -N"${NPAR}${RSUF}" -W"$WGRD" -T"$TREND" -V 2>&1 \
    | tee "$WORK/grdtrend.log" \
    | sed -n 's/^.*Coefficient fit to //p' > "$COEF"

#-------------------- 4. Original minus model (whole grid) ---------------------
echo "==> Computing residual: $INPUT - $TREND -> $OUTPUT"
gmt grdmath "$INPUT" "$TREND" SUB = "$OUTPUT"

echo "==> Residual statistics:"
gmt grdinfo -C "$OUTPUT" | awk '{printf "    region: lon %s ~ %s, lat %s ~ %s\n    z: min = %s, max = %s\n", $2,$3,$4,$5,$6,$7}'

#-------------------- 5. Optional 3-panel figure -------------------------------
if [ "$PLOT" -eq 1 ]; then
    echo "==> Plotting"
    FIG="${BASE}_longwave_suppression"
    DT=$(gmt grdinfo -T20 "$INPUT")     # original and trend share one CPT
    RMAX=$(gmt grdinfo -C "$OUTPUT" | awk '{a=($6<0)?-$6:$6; b=($7<0)?-$7:$7; m=(a>b)?a:b; printf "%.6g", (m>0)?m:1}')
    gmt begin "$FIG" png
        gmt makecpt -Cgeo $DT
        gmt subplot begin 1x3 -Fs9c/7c $FULL_R -JM9c -M1.2c/2.2c -A"(a)"
            gmt subplot set 0 -A"(a) Original"
            gmt grdimage "$INPUT" -Baf
            gmt plot "$POLY" -W1p,red,- -L
            gmt colorbar -DJBC+w9c/0.35c+o0c/1.2c -Baf
            gmt subplot set 1 -A"(b) Trend (-N${NPAR}${RSUF})"
            gmt grdimage "$TREND" -Baf
            gmt plot "$POLY" -W1p,red,- -L
            gmt colorbar -DJBC+w9c/0.35c+o0c/1.2c -Baf
            gmt subplot set 2 -A"(c) Residual"
            gmt makecpt -Cpolar -T-"$RMAX"/"$RMAX"
            gmt grdimage "$OUTPUT" -Baf
            gmt plot "$POLY" -W1p,red,- -L
            gmt colorbar -DJBC+w9c/0.35c+o0c/1.2c -Baf
        gmt subplot end
    gmt end
    echo "    figure: ${FIG}.png"
fi

#-------------------- 6. Keep intermediates (optional) -------------------------
if [ "$KEEP" -eq 1 ]; then
    cp "$WGRD" "${BASE}_weights.grd"
    [ -z "$POLY_FILE" ] && cp "$POLY" "${BASE}_deform_poly.txt"
    echo "==> Intermediate files kept: ${BASE}_weights.grd ${BASE}_deform_poly.txt"
fi

echo "Done:"
echo "  residual field (long wavelength suppressed): $OUTPUT"
echo "  trend surface  (long wavelength signal)    : $TREND"
echo "  trend coefficients                         : $COEF"
echo "Status      : SUCCESS" >> "$LOG"
echo "  run log                                    : $LOG"

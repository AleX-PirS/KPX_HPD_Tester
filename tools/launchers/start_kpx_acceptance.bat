@echo off
cd /d "%~dp0..\.."
py -3 -m mgpd_direct wizard --work .\acceptance %*

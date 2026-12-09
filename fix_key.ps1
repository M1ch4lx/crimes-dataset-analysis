icacls .\aws-key.pem /reset
icacls .\aws-key.pem /grant:r "$($env:USERNAME):(R)"
icacls .\aws-key.pem /inheritance:r
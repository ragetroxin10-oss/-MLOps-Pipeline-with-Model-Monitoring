# Azure ML Deployment Notes

These files are starter specs for teams that want to deploy the Dockerized API to Azure ML managed online endpoints.

Typical flow:

```powershell
az ml online-endpoint create --file endpoint.yml
az ml online-deployment create --file deployment.yml --all-traffic
```

Before running those commands, update image names, workspace, registry, instance type, and secrets for your Azure environment.


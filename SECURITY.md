# 🔒 Security & Setup Guide

## ⚠️ IMPORTANT: Before Using This Project

This project requires Azure cloud credentials to function. **DO NOT** commit real credentials to git.

---

## 📋 Setup Checklist

### 1. **Rotate All Azure Keys** (URGENT!)
Your colleague should know that if they received this via shared storage, the keys in this project may need rotation:

- [ ] Navigate to **Azure Portal** for each resource  
- [ ] Go to **Keys and Endpoint**  
- [ ] Regenerate both primary and secondary keys  
- [ ] Update your `.env` with new keys  

### 2. **Create Local `.env` File**
This file is in `.gitignore` and will never be committed:

```bash
cp .env.example .env
```

Then edit `.env` and add your real Azure credentials:

```env
AZURE_OPENAI_API_KEY=your_actual_key_here
AZURE_SEARCH_API_KEY=your_actual_key_here
# ... etc
```

### 3. **Verify `.gitignore` is Working**
Before committing anything, ensure `.env` is ignored:

```bash
git status  # Should NOT show .env
```

---

## 🔑 Where to Get Each Credential

### Azure OpenAI
1. Go to **Azure Portal** → **Azure OpenAI** resource  
2. Click **Keys and Endpoint**  
3. Copy:  
   - `AZURE_OPENAI_ENDPOINT` = Endpoint URL  
   - `AZURE_OPENAI_API_KEY` = Key 1 or Key 2  

### Azure Cosmos DB  
1. Go to **Azure Portal** → **Cosmos DB** resource  
2. Left menu: **Keys**  
3. Copy:  
   - `COSMOS_DB_URL` = URI  
   - `COSMOS_DB_PRIMARY_KEY` = Primary Key  

### Azure Document Intelligence  
1. Go to **Azure Portal** → **Document Intelligence** resource  
2. Click **Keys and Endpoint**  
3. Copy:  
   - `AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT` = Endpoint  
   - `AZURE_DOCUMENT_INTELLIGENCE_KEY` = Key 1 or Key 2  

### Azure AI Search  
1. Go to **Azure Portal** → **Search** resource  
2. Click **Keys**  
3. Copy:  
   - `AZURE_SEARCH_ENDPOINT` = Endpoint  
   - `AZURE_SEARCH_API_KEY` = Primary pepin Key  

---

## 🛡️ Best Practices

### For Local Development
✅ Use `.env` file (ignored by git)  
✅ Use `.env.local` for machine-specific overrides  
✅ Never commit `.env`  

### For CI/CD & Deployment  
✅ Use **Azure Key Vault** or **GitHub Secrets**  
✅ Use **Managed Identity** (no keys in code)  
✅ Rotate keys regularly  
✅ Use separate credentials per environment (dev/prod)  

### For Sharing Code  
✅ Share `.env.example` (template only)  
✅ **Never** share `.env` or actual keys  
✅ Ensure `.gitignore` blocks all secret files  
✅ Use a secrets manager (Azure Key Vault, 1Password, etc.)  

---

## 🚀 Quick Start

1. **Clone/download the project**
2. **Copy template:**  
   ```bash
   cp .env.example .env
   ```
3. **Edit `.env`** with your Azure credentials (see section above)
4. **Install dependencies:**  
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   # or: source .venv/bin/activate  # macOS/Linux
   pip install -r requirements.txt
   ```
5. **Run the pipeline:**  
   ```bash
   python run_full_pipeline.py --output predictions.json
   ```

---

## 🔍 Verify Setup

Test that your credentials work:

```bash
python -c "from config.settings import get_settings; settings = get_settings(); print('✓ All keys loaded successfully')"
```

If you see `✓`, you're good to go!

---

## 📚 Additional Resources

- [Azure Key Vault Documentation](https://learn.microsoft.com/en-us/azure/key-vault/)  
- [GitHub - Managing Secrets](https://docs.github.com/en/actions/security-guides/using-secrets-in-github-actions)  
- [12 Factor App - Config](https://12factor.net/config)  

---

## ❓ Troubleshooting

**"ModuleNotFoundError: No module named 'config'"**  
→ Make sure you're in the project root and using the correct `.venv`

**"Invalid API Key"**  
→ Check your `.env` file has the correct keys (copy-paste from Azure Portal)

**"ConnectionError"**  
→ Check your Azure resource endpoints are correct (include https:// and don't add trailing slashes)

---

If you have questions, check the [REpepE.md](REpepE.md) or contact the project maintainer.

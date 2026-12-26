# 🤖 Instrukcja konfiguracji i uruchomienia robota KINOVA

Ten dokument zawiera podstawowe informacje niezbędne do podłączenia, skonfigurowania i programowania robota KINOVA (np. Gen3) z poziomu komputera PC.

---

## 1. Wstępna konfiguracja sieci (PC)
Aby sterować robotem z komputera, wymagane jest poprawne skonfigurowanie połączenia sieciowego:
1. Podłącz robota KINOVA do komputera za pomocą **kabla Ethernetowego**.
2. Wejdź w ustawienia sieciowe systemu i zmień konfigurację **IPv4** karty sieciowej, do której podłączony jest robot, na:
   - Adres IP: `192.168.1.11`
   - Maska podsieci: `255.255.255.0` (domyślna)
3. Po poprawnym skonfigurowaniu, przejdź w przeglądarce pod adres: **http://192.168.1.10**
4. Zaloguj się przy użyciu domyślnych danych:
   - Login: `admin`
   - Hasło: `admin`

---

## 2. Funkcje panelu webowego
Po zalogowaniu się do interfejsu webowego KINOVY masz dostęp do m.in.:
- 📷 Podglądu z kamery robota.
- ⚙️ Konfiguracji zaawansowanych parametrów ruchowych.
- 🔄 Aktualizacji oprogramowania robota.
- 🎮 Bindowania (przypisywania) funkcji do przycisków pada sterującego.
- 📦 Ustawiania pozycji "package" (pozycja do bezpiecznego chowania robota w skrzyni).

---

## 3. Uruchamianie własnego kodu (Python)
Twórcy dostarczają biblioteki do Pythona, C++ i ROS2. Poniżej znajduje się instrukcja dla środowiska **Python**:

### Wymagania:
- **Python** w wersji `3.10`
- Zainstalowana biblioteka **KORTEX API**

### Instalacja Kortex API:
1. Pobierz plik `.whl` ze strony:  
   [https://artifactory.kinovaapps.com/ui/native/generic-local-public/kortex/API/2.8.0](https://artifactory.kinovaapps.com/ui/native/generic-local-public/kortex/API/2.8.0)
2. Zainstaluj pobrany plik w swoim środowisku wirtualnym przez terminal/PowerShell:  
   ```bash
   pip install nazwa_pobranego_pliku.whl

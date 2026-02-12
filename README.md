# Smart-Task-Automator

A Python-based automation tool that uses AI to prioritize daily tasks based on deadlines and importance levels. 

## 🚀 Features
- **Auto-Priority:** Uses a weighted algorithm to sort tasks dynamically.
- **Google Calendar Sync:** Automatically pushes high-priority tasks to your calendar via Google API.
- **NLP Interface:** Users can add tasks using natural language like "I need to finish the report by Friday at 5 PM."

## 🛠 Tech Stack
- **Language:** Python 3.9
- **Libraries:** Requests, Pandas, Scikit-learn
- **APIs:** Google Calendar API, OpenAI GPT-4

## 📈 Results
- Reduced manual task scheduling time by 30% for beta users.
- Successfully handled over 1,000 tasks in a single stress-test environment.

## 🚧 Challenges
One major challenge was handling API rate limits when syncing large numbers of tasks. I implemented a **back-off algorithm** and **caching** to resolve this.

import { useState } from 'react';

const API_URL = 'http://127.0.0.1:8000/chat';

export default function App() {
  const [message, setMessage] = useState('Current weather in Lahore?');
  const [city, setCity] = useState('Lahore');
  const [forceRefresh, setForceRefresh] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');

  async function handleSubmit(e) {
    e.preventDefault();
    setLoading(true);
    setError('');
    setResult(null);

    try {
      const response = await fetch(API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message,
          city: city.trim() || null,
          force_refresh: forceRefresh,
        }),
      });

      if (!response.ok) {
        throw new Error(`Backend returned ${response.status}`);
      }

      const data = await response.json();
      setResult(data.response);
    } catch (err) {
      setError(err.message || 'Something went wrong');
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page">
      <section className="card">
        <h1>Weather Forecast LLM System</h1>
        <p className="subtitle">
          Ask general weather questions or request current weather for a city. The backend uses LangChain, OpenAI, global cache, and RapidAPI.
        </p>

        <form onSubmit={handleSubmit} className="form">
          <label>
            Your weather question
            <textarea value={message} onChange={(e) => setMessage(e.target.value)} rows="4" />
          </label>

          <label>
            City, optional but recommended for current weather
            <input value={city} onChange={(e) => setCity(e.target.value)} placeholder="e.g., Lahore" />
          </label>

          <label className="checkbox">
            <input type="checkbox" checked={forceRefresh} onChange={(e) => setForceRefresh(e.target.checked)} />
            Force refresh from RapidAPI
          </label>

          <button disabled={loading}>{loading ? 'Checking...' : 'Ask Weather Agent'}</button>
        </form>

        {error && <div className="error">{error}</div>}

        {result && (
          <section className="result">
            <h2>JSON Response</h2>
            <pre>{JSON.stringify(result, null, 2)}</pre>
          </section>
        )}
      </section>
    </main>
  );
}

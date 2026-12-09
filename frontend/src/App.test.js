import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';

const DETECT_RESPONSE = {
  verdict: 'FAKE',
  confidence: 0.93,
  bert_label: 'FAKE',
  bert_confidence: 0.88,
  bert_probabilities: { REAL: 0.07, FAKE: 0.88, UNVERIFIED: 0.05 },
  factcheck_verdict: 'FAKE',
  factcheck_confidence: 0.92,
  factcheck_summary: 'Snopes rated this False',
  factcheck_sources: [],
  graph_score: -1,
  graph_features: {},
  processing_time_ms: 12.3,
  components_used: ['bert', 'factcheck'],
  explanation: 'Verdict: FAKE.',
};

function mockFetch(detectImpl) {
  global.fetch = jest.fn((url) => {
    if (String(url).endsWith('/health')) {
      return Promise.resolve({ ok: true, json: async () => ({ status: 'ok' }) });
    }
    return detectImpl(url);
  });
}

afterEach(() => {
  delete global.fetch;
});

test('renders the detector and reports the API as live', async () => {
  mockFetch(() => Promise.reject(new Error('unexpected')));
  render(<App />);
  expect(screen.getByText(/fake news detector/i)).toBeInTheDocument();
  expect(await screen.findByText('API LIVE')).toBeInTheDocument();
});

test('shows the API as down when the health check fails', async () => {
  global.fetch = jest.fn(() => Promise.reject(new TypeError('Failed to fetch')));
  render(<App />);
  expect(await screen.findByText('API DOWN')).toBeInTheDocument();
});

test('analyzing a demo article shows its result', async () => {
  mockFetch(() => Promise.reject(new Error('unexpected')));
  render(<App />);
  userEvent.click(screen.getByRole('button', { name: /federal reserve raises interest rates/i }));
  expect(await screen.findByText(/overall confidence/i, {}, { timeout: 3000 })).toBeInTheDocument();
});

test('custom analysis requires a headline and posts it to /detect', async () => {
  mockFetch(() => Promise.resolve({ ok: true, json: async () => DETECT_RESPONSE }));
  render(<App />);
  userEvent.click(screen.getByRole('tab', { name: /analyze custom/i }));

  const runButton = screen.getByRole('button', { name: /run detection/i });
  expect(runButton).toBeDisabled();

  userEvent.type(screen.getByLabelText(/article headline or claim/i), '  Coffee cures cancer  ');
  expect(runButton).toBeEnabled();
  userEvent.click(runButton);

  expect(await screen.findByText(/overall confidence/i)).toBeInTheDocument();
  const detectCall = global.fetch.mock.calls.find(([url]) => String(url).endsWith('/detect'));
  expect(detectCall).toBeDefined();
  expect(JSON.parse(detectCall[1].body)).toEqual({ title: 'Coffee cures cancer', body: '' });
  expect(screen.getByText('Snopes rated this False')).toBeInTheDocument();
});

test('shows a server validation error returned by the API', async () => {
  mockFetch(() => Promise.resolve({
    ok: false,
    status: 422,
    statusText: 'Unprocessable Entity',
    json: async () => ({ detail: [{ msg: 'String should have at most 2000 characters' }] }),
  }));
  render(<App />);
  userEvent.click(screen.getByRole('tab', { name: /analyze custom/i }));
  userEvent.type(screen.getByLabelText(/article headline or claim/i), 'Something');
  userEvent.click(screen.getByRole('button', { name: /run detection/i }));

  const alert = await screen.findByRole('alert');
  expect(alert).toHaveTextContent('Detection failed (422): String should have at most 2000 characters');
});

test('shows a backend-unreachable error on network failure', async () => {
  mockFetch(() => Promise.reject(new TypeError('Failed to fetch')));
  render(<App />);
  userEvent.click(screen.getByRole('tab', { name: /analyze custom/i }));
  userEvent.type(screen.getByLabelText(/article headline or claim/i), 'Something');
  userEvent.click(screen.getByRole('button', { name: /run detection/i }));

  const alert = await screen.findByRole('alert');
  expect(alert).toHaveTextContent(/cannot reach the backend/i);
  await waitFor(() => expect(screen.getByText('API DOWN')).toBeInTheDocument());
});

test('pressing Enter twice sends a single request', async () => {
  let resolveDetect;
  mockFetch(() => new Promise((resolve) => { resolveDetect = resolve; }));
  render(<App />);
  userEvent.click(screen.getByRole('tab', { name: /analyze custom/i }));
  const input = screen.getByLabelText(/article headline or claim/i);
  userEvent.type(input, 'Something{enter}{enter}');

  await waitFor(() => {
    const detectCalls = global.fetch.mock.calls.filter(([url]) => String(url).endsWith('/detect'));
    expect(detectCalls).toHaveLength(1);
  });
  resolveDetect({ ok: true, json: async () => DETECT_RESPONSE });
  expect(await screen.findByText(/overall confidence/i)).toBeInTheDocument();
});

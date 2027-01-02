using System.Collections.Concurrent;

namespace Derma.API.Services
{
    public class TokenBlacklist
    {
       
        private readonly ConcurrentDictionary<string, DateTime> _revoked = new();

        public void Revoke(string jti, DateTime expiresAt) {
            Cleanup();
            _revoked[jti] = expiresAt;}

        public bool IsRevoked(string jti) => _revoked.ContainsKey(jti);

        // usuwanie rekordów po wygaśnięciu tokenu (niepotrzebne)
        private void Cleanup()
        {
            var now = DateTime.UtcNow;
            foreach (var pair in _revoked)
                if (pair.Value < now)
                    _revoked.TryRemove(pair.Key, out _);
        }
    }
}
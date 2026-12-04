import sys
from core.database import execute_post_viva_biometric_purge, initialize_database


def print_usage():
    print(
        """
Usage: python run_all.py <command>

Commands:
  init-db     Create relational tables & seed instructor/student test accounts
  test        Run automated TC-01 through TC-08 integration & concurrency suite
  serve       Start the Flask Capstone web server on http://127.0.0.1:5000
  analyze     Export Stage 8 CSV tables, threshold sweep & ROC plots to outputs/
  purge       Execute post-viva permanent deletion of biometric templates & logs
"""
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print_usage()
        sys.exit(1)

    cmd = sys.argv[1].lower()
    if cmd == "init-db":
        initialize_database()
        print("Database initialized and seeded successfully.")
    elif cmd == "test":
        from evaluation.test_suite_tc01_tc08 import run_automated_verification_suite
        run_automated_verification_suite()
    elif cmd == "serve":
        from api.server import app
        app.run(host="127.0.0.1", port=5000, debug=False)
    elif cmd == "analyze":
        from evaluation.stage8_statistical_analysis import export_live_stage8_telemetry
        export_live_stage8_telemetry()
    elif cmd == "purge":
        res = execute_post_viva_biometric_purge()
        print("Biometric Purge Complete:", res)
    else:
        print_usage()
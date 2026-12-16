package fixtures;

class Base {
    int score(int value) {
        return value;
    }
}

// Worker documentation.
class Worker extends Base implements Runnable {
    int total;
    static int shared;

    public void run() {
        total++;
    }

    int score(int value) {
        for (int index = 0; index < value; index++) {
            if (index > 3 && total > 0) {
                total += index;
            }
        }
        return total;
    }
}
